"""fusq4.py - camera-LiDAR 3D detection II: shared bird's-eye view and object queries, first-pass check (S-train).

    python p4/fusq4.py --model bevfusion      # bevfusion autoalign_v2 transfusion futr3d deepinteraction cmt
Data, metric, references and rules are those of fusion3d.py (KITTI object, one front camera; the papers use nuScenes with six cameras).
Query models: the boxes of the test come from the object queries (one-to-one matching); a dense heatmap head is trained beside them and
only starts the queries where the paper does so. Compact re-implementations of the main idea of each paper, not the authors' code.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import fusion3d as B
from cambev4 import Net as Cam
from fusion3d import C, uv, pick
from semidet3d import CELL, NC, S, decode

NOTES = {
    "bevfusion": "BEVFusion (Liu et al. 2023): camera features lifted with a predicted depth distribution into the same bird's-eye view as "
                 "the LiDAR features, joined by a convolutional fuser",
    "autoalign_v2": "AutoAlignV2 (Chen et al. 2022): every bird's-eye-view cell samples the image at learned offsets around its projection "
                    "(cross-domain deformable attention)",
    "transfusion": "TransFusion (Bai et al. 2022): queries from the LiDAR heatmap, first decoder layer on the bird's-eye view, second on the "
                   "image with a Gaussian mask around the projected query",
    "futr3d": "FUTR3D (Chen et al. 2023): learned 3D reference points sample every sensor, features joined per query, references refined "
              "layer by layer",
    "deepinteraction": "DeepInteraction (Yang et al. 2022): both sensors keep their own representation and exchange features in both "
                       "directions, the decoder alternates between them",
    "cmt": "CMT (Yan et al. 2023): bird's-eye-view and image tokens with 3D coordinate encodings in one global cross-attention, anchor "
           "point queries",
}
QUERY, D = ("transfusion", "futr3d", "deepinteraction", "cmt"), 128


def lin(i, o):
    return nn.Sequential(nn.Linear(i, D), nn.ReLU(), nn.Linear(D, o))


def bevpos(n, dev):
    g = (torch.arange(n, device=dev) + 0.5) / n
    x, y = torch.meshgrid(g, g, indexing="ij")
    return torch.stack([x, y], -1).reshape(1, -1, 2)


def sine(p, d=D):
    """sine encoding of coordinates in [0, 1], [.., k] -> [.., k * d / 2]"""
    f = 2 ** torch.linspace(0, 7, d // 4, device=p.device) * 3.14159
    return torch.cat([(p[..., None] * f).sin(), (p[..., None] * f).cos()], -1).flatten(-2)


class Layer(nn.Module):
    """self-attention, cross-attention with an optional additive mask, feed-forward"""
    def __init__(self, k=D):
        super().__init__()
        self.sa, self.ca = (nn.MultiheadAttention(D, 8, batch_first=True, kdim=x, vdim=x) for x in (D, k))
        self.ff, self.n = nn.Sequential(nn.Linear(D, 4 * D), nn.ReLU(), nn.Linear(4 * D, D)), nn.ModuleList([nn.LayerNorm(D) for _ in range(3)])

    def forward(self, q, pos, mem=None, mpos=0, mask=None, sampled=None):
        h = self.n[0](q)
        q = q + self.sa(h + pos, h + pos, h, need_weights=False)[0]
        h = self.n[1](q)
        if sampled is not None:
            q = q + sampled
        else:
            m = None if mask is None else mask.repeat_interleave(8, 0).to(h.dtype)
            q = q + self.ca(h + pos, mem + mpos, mem, attn_mask=m, need_weights=False)[0]
        return q + self.ff(self.n[2](q))


class Net(B.Net):
    def __init__(self, m, pre=True):
        super().__init__(m, pre)
        c2 = lambda i, o, k=3: nn.Sequential(nn.Conv2d(i, o, k, 1, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU())     # noqa: E731
        if m == "bevfusion":
            self.dep, self.red, self.fuse = nn.Conv2d(C, 48, 1), c2(C, C), c2(128 + C, 128)
        if m == "autoalign_v2":
            self.off, self.w, self.vq, self.fuse = nn.Conv2d(128, 32, 1), nn.Conv2d(128, 16, 1), nn.Linear(C, C), c2(128 + C, 128)
            nn.init.zeros_(self.off.weight)
            nn.init.uniform_(self.off.bias, -0.03, 0.03)
        if m in QUERY:
            self.ly = nn.ModuleList([Layer(C if (m == "transfusion" and n == 1) else D) for n in range(2 if m == "transfusion" else 3)])
            self.pe, self.box = lin(D, D), nn.ModuleList([lin(D, NC + 10) for _ in self.ly])
            for b in self.box:
                nn.init.constant_(b[-1].bias[:NC], -4.0)
                nn.init.zeros_(b[-1].weight[NC:])
            self.cls = nn.Embedding(NC, D)
            self.ip = nn.Linear(C, D)
        if m in ("futr3d", "cmt"):
            self.ref = nn.Parameter(torch.rand(150, 2))
            self.q0 = nn.Parameter(torch.randn(150, D) * 0.02)
        if m == "futr3d":
            self.lo, self.lw = nn.ModuleList([nn.Linear(D, 8) for _ in range(3)]), nn.ModuleList([nn.Linear(D, 4) for _ in range(3)])
            self.mix = nn.ModuleList([lin(2 * D, D) for _ in range(3)])
        if m == "deepinteraction":
            self.b2i, self.i2b, self.f1, self.f2 = nn.Linear(128, C), nn.Linear(C, 128), c2(2 * C, C), c2(256, 128)
            self.rb, self.ri = lin(128 * 9, D), lin(C * 9, D)
        if m == "cmt":
            self.pb, self.pi = lin(D, D), lin(D // 2 * 12, D)

    # ---------------------------------------------------------------- both sensors in one bird's-eye view
    def lss(self, f, aug, P):
        g = F.avg_pool2d(f, 2)
        de, g = self.dep(g).float().softmax(1), self.red(g).float()
        n = S // 2
        q = Cam.rays(self, P, *g.shape[-2:])
        k = aug.fwd(q.flatten(1, 3), torch.zeros(len(q), 1, 8, device=q.device))[0]
        i, j = (k[..., 0] / (2 * CELL)).floor().long(), ((k[..., 1] + 25.6) / (2 * CELL)).floor().long()
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n) & (k[..., 2] > -4) & (k[..., 2] < 2)
        v = (de[:, :, None] * g[:, None]).permute(0, 1, 3, 4, 2).flatten(1, 3)[ok]
        t = (torch.arange(len(q), device=q.device)[:, None] * n * n + i * n + j)[ok]
        o = torch.zeros(len(q) * n * n, C, device=q.device).index_add_(0, t, v)
        return F.interpolate(o.reshape(-1, n, n, C).permute(0, 3, 1, 2), size=(S, S), mode="bilinear", align_corners=False)

    def cells(self, n, z, aug, P):
        """image coordinates of the bird's-eye-view cells at height z"""
        g = bevpos(n, P.device).expand(len(P), -1, -1) * 51.2
        q = torch.cat([g[..., :1], g[..., 1:] - 25.6, torch.full_like(g[..., :1], z)], -1)
        return uv(aug.back(q), P)

    # ---------------------------------------------------------------- queries
    def decode_q(self, q, r, n):
        """query -> class logits, box parameters; r [B K 2] reference in [0, 1]"""
        o = self.box[n](q).float()
        xy = r * 51.2 + o[..., NC:NC + 2] * 4
        return o[..., :NC], torch.cat([xy[..., :1], xy[..., 1:] - 25.6, o[..., NC + 2:]], -1)               # x y z logl logw logh sin cos + 2 unused

    def forward(self, p, im, P, aug, b0=None):
        m, x, n = self.m, {"loss": 0.0}, len(p)
        q = aug.fwd(p, torch.zeros(n, 1, 8, device=p.device))[0]
        if m == "lidar":
            h = self.bev(q)
            return self.det.hm(h).float(), self.det.rg(h).float(), x
        f, z = self.img(im)
        h = self.bev(q)
        if m == "bevfusion":
            h = self.fuse(torch.cat([h, self.lss(f, aug, P)], 1))
        elif m == "autoalign_v2":
            g = F.avg_pool2d(h, 2)
            nn_ = S // 2
            o, w = self.off(g).float().flatten(2).transpose(1, 2).reshape(n, -1, 4, 4, 2), self.w(g).float().flatten(2).transpose(1, 2).softmax(-1)
            v = 0
            for k, zz in enumerate((-1.8, -1.2, -0.6, 0.2)):
                t, vis = self.cells(nn_, zz, aug, P)
                t = (t[:, :, None] + o[:, :, k]).reshape(n, -1, 2)
                v = v + (pick(f, t, vis.repeat_interleave(4, 1)).reshape(n, nn_ * nn_, 4, C) * w[..., 4 * k:4 * k + 4, None]).sum(2)
            v = self.vq(v).transpose(1, 2).reshape(n, C, nn_, nn_)
            h = self.fuse(torch.cat([h, F.interpolate(v, size=(S, S), mode="bilinear", align_corners=False)], 1))
        elif m == "deepinteraction":                                                                  # exchange in both directions
            u, vis = uv(p, P)
            g = torch.stack([q[..., 1] / 25.6, q[..., 0] / 25.6 - 1], -1)
            hh, ww = f.shape[-2:]
            i, j = ((u[..., 1] + 1) / 2 * hh).long().clamp(0, hh - 1), ((u[..., 0] + 1) / 2 * ww).long().clamp(0, ww - 1)
            k = torch.arange(n, device=p.device)[:, None] * hh * ww + i * ww + j
            v = self.b2i(pick(h, g, g.abs().amax(-1) <= 1)).float()
            cn = torch.zeros(n * hh * ww, device=p.device).index_add_(0, k[vis], torch.ones_like(p[..., 0])[vis]).clamp_min(1)
            a = (torch.zeros(n * hh * ww, C, device=p.device).index_add_(0, k[vis], v[vis]) / cn[:, None]).reshape(n, hh, ww, C).permute(0, 3, 1, 2)
            t, ok = self.cells(S // 2, -1.0, aug, P)
            w = self.i2b(pick(f, t, ok)).transpose(1, 2).reshape(n, 128, S // 2, S // 2)
            f, h = f + self.f1(torch.cat([f, a], 1)), h + self.f2(torch.cat([h, F.interpolate(w, size=(S, S), mode="bilinear", align_corners=False)], 1))
        lo, rg = self.det.hm(h).float(), self.det.rg(h).float()
        if m not in QUERY:
            return lo, rg, x
        if m in ("transfusion", "deepinteraction"):                                                   # queries from the heatmap
            with torch.no_grad():
                b, _, _ = decode(torch.sigmoid(lo), rg, 100)
                r = torch.stack([b[..., 1] / 51.2, b[..., 2] / 51.2 + 0.5], -1).clamp(0, 1)
            qe = pick(h, torch.stack([r[..., 1], r[..., 0]], -1) * 2 - 1, torch.ones_like(r[..., 0])) + self.cls(b[..., 0].long().clamp(0, NC - 1))
        else:
            r, qe = self.ref.clamp(0, 1)[None].expand(n, -1, -1), self.q0[None].expand(n, -1, -1)
        out = []
        for k, ly in enumerate(self.ly):
            pos = self.pe(sine(r))
            q3 = torch.stack([r[..., 0] * 51.2, r[..., 1] * 51.2 - 25.6, torch.full_like(r[..., 0], -0.9)], -1)
            g = torch.stack([r[..., 1], r[..., 0]], -1) * 2 - 1
            if m == "transfusion":
                if k == 0:
                    mem, mp = F.avg_pool2d(h, 4).flatten(2).transpose(1, 2), sine(bevpos(S // 4, p.device))
                    d = torch.cdist(r, bevpos(S // 4, p.device).expand(n, -1, -1)) * 51.2
                    qe = ly(qe, pos, mem, mp, -(d ** 2) / (2 * 4.0 ** 2))
                else:
                    a = F.avg_pool2d(f, 2)
                    hh, ww = a.shape[-2:]
                    yy, xx = torch.meshgrid((torch.arange(hh, device=p.device) + 0.5) / hh * 2 - 1, (torch.arange(ww, device=p.device) + 0.5) / ww * 2 - 1,
                                            indexing="ij")
                    t, vis = uv(aug.back(q3), P)
                    d = ((t[:, :, None] - torch.stack([xx, yy], -1).reshape(1, 1, -1, 2)) * torch.tensor([3.25, 1.0], device=p.device)).pow(2).sum(-1)
                    s = (3.0 / q3[..., :1].clamp_min(3)).clamp(0.08, 1)
                    qe = qe + (ly(qe, pos, a.flatten(2).transpose(1, 2), 0, (-d / (2 * s ** 2)).clamp_min(-50)) - qe) * vis[..., None]
            elif m == "futr3d":
                off = self.lo[k](qe).float().reshape(n, -1, 4, 2) * 0.05
                w = self.lw[k](qe).softmax(-1)[..., None]
                gg = (g[:, :, None] + off).flatten(1, 2)
                a = (pick(h, gg, torch.ones_like(gg[..., 0])).reshape(n, -1, 4, D) * w).sum(2)
                t, vis = uv(aug.back(q3), P)
                t = (t[:, :, None] + off).flatten(1, 2)
                i = (self.ip(pick(f, t, vis.repeat_interleave(4, 1)).reshape(n, -1, 4, C)) * w).sum(2)
                qe = ly(qe, pos, sampled=self.mix[k](torch.cat([a.to(i.dtype), i], -1)))
            elif m == "deepinteraction":
                e = torch.linspace(-1, 1, 3, device=p.device)
                ey, ex = (v.flatten() for v in torch.meshgrid(e, e, indexing="ij"))
                if k % 2 == 0:
                    gg = (g[:, :, None] + torch.stack([ex, ey], -1) * 0.06).flatten(1, 2)
                    qe = ly(qe, pos, sampled=self.rb(pick(h, gg, torch.ones_like(gg[..., 0])).reshape(n, -1, 9 * 128)))
                else:
                    t, vis = uv(aug.back(q3), P)
                    s = (4.0 / q3[..., 0].clamp_min(4))[..., None, None]
                    t = (t[:, :, None] + torch.stack([ex * 0.3, ey], -1) * s * 0.6).flatten(1, 2)
                    qe = ly(qe, pos, sampled=self.ri(pick(f, t, vis.repeat_interleave(9, 1)).reshape(n, -1, 9 * C)))
            else:                                                                                        # cmt
                if k == 0:
                    a = F.avg_pool2d(f, 2)
                    hh, ww = a.shape[-2:]
                    ry = aug.fwd(Cam.rays(self, P, hh, ww)[:, [2, 6, 12, 20, 30, 42]].flatten(1, 3), torch.zeros(n, 1, 8, device=p.device))[0]
                    ry = torch.stack([ry[..., 0] / 51.2, ry[..., 1] / 51.2 + 0.5], -1).reshape(n, 6, hh * ww, 2).transpose(1, 2).flatten(2)
                    mem = torch.cat([F.avg_pool2d(h, 4).flatten(2).transpose(1, 2), self.ip(a.flatten(2).transpose(1, 2))], 1)
                    mp = torch.cat([self.pb(sine(bevpos(S // 4, p.device))).expand(n, -1, -1), self.pi(sine(ry))], 1)
                qe = ly(qe, pos, mem, mp)
            c, b = self.decode_q(qe, r, k)
            out.append((c, b))
            if m == "futr3d":
                r = torch.stack([b[..., 0] / 51.2, b[..., 1] / 51.2 + 0.5], -1).detach().clamp(0, 1)
        x["q"] = out[-1]
        if b0 is not None:
            gt = aug.fwd(p[:, :1], b0)[1]
            x["loss"] = sum(set_loss(c, b, gt) for c, b in out) / len(out)
        return lo, rg, x


def params(b):
    """boxes [.. 8] -> x y z, log sizes, sin cos"""
    return torch.cat([b[..., 1:4], b[..., 4:7].clamp_min(0.1).log(), b[..., 7:].sin(), b[..., 7:].cos()], -1)


def set_loss(c, b, gt):
    from scipy.optimize import linear_sum_assignment
    b, tot, n = b[..., :8], 0.0, 0
    y, prob = torch.zeros_like(c), torch.sigmoid(c)
    w = torch.tensor([1, 1, 1, 1, 1, 1, .5, .5], device=c.device)
    for i in range(len(c)):
        g = gt[i][(gt[i][:, 0] >= 0) & (gt[i][:, 1] > 0) & (gt[i][:, 1] < 51.2) & (gt[i][:, 2].abs() < 25.6)]
        if not len(g):
            continue
        t, k = params(g), g[:, 0].long()
        with torch.no_grad():
            cost = (torch.cdist(b[i, :, :2], t[:, :2], p=1) * 0.5 - 2 * prob[i][:, k]).float().cpu().numpy()
            r, a = (torch.from_numpy(v).to(c.device) for v in linear_sum_assignment(cost))
        y[i, r, k[a]] = 1
        tot = tot + (F.smooth_l1_loss(b[i, r], t[a], reduction="none") * w).sum()
        n += len(g)
    f = (prob - y).abs() ** 2 * torch.where(y > 0, 0.25, 0.75) * F.binary_cross_entropy_with_logits(c, y, reduction="none")
    return (4 * f.sum() + tot) / max(1, n)


_boxes = B.boxes


def boxes(lo, rg, x):
    if "q" not in x:
        return _boxes(lo, rg, x)
    c, b = x["q"]
    s, k = torch.sigmoid(c).flatten(1).topk(40)
    j, k = k // NC, k % NC
    b = b.gather(1, j[..., None].expand(-1, -1, b.shape[-1]))
    return torch.cat([k[..., None].float(), b[..., :3], b[..., 3:6].clamp(-3, 3).exp(), torch.atan2(b[..., 6:7], b[..., 7:8])], -1), s


if __name__ == "__main__":
    B.Net, B.boxes = Net, boxes
    B.NOTES.clear()
    B.NOTES.update(NOTES, lidar="LiDAR only")
    B.main()
