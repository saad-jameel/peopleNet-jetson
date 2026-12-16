import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

NEW, TRACKED, LOST, REMOVED = 0, 1, 2, 3


class KalmanFilter:
    """Constant-velocity Kalman filter on (x, y, aspect, height), as in ByteTrack."""

    def __init__(self):
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, 4 + i] = 1.0
        self.H = np.eye(4, 8)
        self.wp = 1.0 / 20
        self.wv = 1.0 / 160

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self.wp * h, 2 * self.wp * h, 1e-2, 2 * self.wp * h,
               10 * self.wv * h, 10 * self.wv * h, 1e-5, 10 * self.wv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self.wp * h, self.wp * h, 1e-2, self.wp * h,
               self.wv * h, self.wv * h, 1e-5, self.wv * h]
        mean = self.F.dot(mean)
        cov = self.F.dot(cov).dot(self.F.T) + np.diag(np.square(std))
        return mean, cov

    def update(self, mean, cov, z):
        h = mean[3]
        r = np.diag(np.square([self.wp * h, self.wp * h, 1e-1, self.wp * h]))
        s = self.H.dot(cov).dot(self.H.T) + r
        pht = cov.dot(self.H.T)
        k = np.linalg.solve(s, pht.T).T
        mean = mean + k.dot(z - self.H.dot(mean))
        cov = cov - k.dot(s).dot(k.T)
        return mean, cov


def tlwh_to_xyah(t):
    return np.array([t[0] + t[2] / 2.0, t[1] + t[3] / 2.0, t[2] / max(t[3], 1e-6), t[3]])


class Track:
    def __init__(self, tlwh, score, det):
        self.tlwh0 = np.asarray(tlwh, dtype=float)
        self.score = score
        self.det = det
        self.mean = None
        self.cov = None
        self.state = NEW
        self.activated = False
        self.track_id = 0
        self.frame_id = 0
        self.start_frame = 0

    @property
    def tlwh(self):
        if self.mean is None:
            return self.tlwh0.copy()
        w = self.mean[2] * self.mean[3]
        h = self.mean[3]
        return np.array([self.mean[0] - w / 2.0, self.mean[1] - h / 2.0, w, h])

    @property
    def tlbr(self):
        t = self.tlwh
        return np.array([t[0], t[1], t[0] + t[2], t[1] + t[3]])

    def predict(self, kf):
        mean = self.mean.copy()
        if self.state != TRACKED:
            mean[7] = 0
        self.mean, self.cov = kf.predict(mean, self.cov)

    def activate(self, kf, frame_id, track_id):
        self.track_id = track_id
        self.mean, self.cov = kf.initiate(tlwh_to_xyah(self.tlwh0))
        self.state = TRACKED
        self.activated = frame_id == 1
        self.frame_id = frame_id
        self.start_frame = frame_id

    def update(self, kf, new, frame_id):
        self.mean, self.cov = kf.update(self.mean, self.cov, tlwh_to_xyah(new.tlwh0))
        self.state = TRACKED
        self.activated = True
        self.frame_id = frame_id
        self.score = new.score
        self.det = new.det


def iou_distance(a_tracks, b_tracks):
    if not a_tracks or not b_tracks:
        return np.zeros((len(a_tracks), len(b_tracks)))
    a = np.array([t.tlbr for t in a_tracks])
    b = np.array([t.tlbr for t in b_tracks])
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return 1.0 - inter / np.maximum(union, 1e-6)


def fuse_score(cost, dets):
    if cost.size == 0:
        return cost
    scores = np.array([d.score for d in dets])[None, :]
    return 1.0 - (1.0 - cost) * scores


def assign(cost, thresh):
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    pairs = []
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(cost)
        pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= thresh]
    else:
        used_r, used_c = set(), set()
        for idx in np.argsort(cost, axis=None):
            r, c = divmod(int(idx), cost.shape[1])
            if cost[r, c] > thresh:
                break
            if r not in used_r and c not in used_c:
                used_r.add(r)
                used_c.add(c)
                pairs.append((r, c))
    mr = set(r for r, _ in pairs)
    mc = set(c for _, c in pairs)
    return (pairs, [r for r in range(cost.shape[0]) if r not in mr],
            [c for c in range(cost.shape[1]) if c not in mc])


class ByteTracker:
    """ByteTrack: two-stage IoU association, high-score then low-score detections."""

    def __init__(self, track_thresh=0.5, match_thresh=0.8, track_buffer=30, frame_rate=30, low_thresh=0.1):
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.low_thresh = low_thresh
        self.det_thresh = track_thresh + 0.1
        self.max_time_lost = int(frame_rate / 30.0 * track_buffer)
        self.kf = KalmanFilter()
        self.tracked = []
        self.lost = []
        self.frame_id = 0
        self.next_id = 1

    def update(self, dets):
        """dets: list of (tlwh, score, handle). Returns tracks shown this frame; track.det is the matched handle."""
        self.frame_id += 1
        fid = self.frame_id
        high = [Track(t, s, h) for t, s, h in dets if s >= self.track_thresh]
        low = [Track(t, s, h) for t, s, h in dets if self.low_thresh < s < self.track_thresh]
        activated, refound, lost, removed = [], [], [], []

        unconfirmed = [t for t in self.tracked if not t.activated]
        confirmed = [t for t in self.tracked if t.activated]
        pool = confirmed + [t for t in self.lost if t not in confirmed]
        for t in pool:
            t.det = None
            t.predict(self.kf)
        for t in unconfirmed:
            t.det = None

        cost = fuse_score(iou_distance(pool, high), high)
        pairs, u_track, u_high = assign(cost, self.match_thresh)
        for r, c in pairs:
            t = pool[r]
            (activated if t.state == TRACKED else refound).append(t)
            t.update(self.kf, high[c], fid)

        rest = [pool[i] for i in u_track if pool[i].state == TRACKED]
        pairs, u_rest, _ = assign(iou_distance(rest, low), 0.5)
        for r, c in pairs:
            t = rest[r]
            (activated if t.state == TRACKED else refound).append(t)
            t.update(self.kf, low[c], fid)
        for i in u_rest:
            t = rest[i]
            if t.state != LOST:
                t.state = LOST
                lost.append(t)

        left = [high[i] for i in u_high]
        cost = fuse_score(iou_distance(unconfirmed, left), left)
        pairs, u_unconf, u_left = assign(cost, 0.7)
        for r, c in pairs:
            unconfirmed[r].update(self.kf, left[c], fid)
            activated.append(unconfirmed[r])
        for i in u_unconf:
            unconfirmed[i].state = REMOVED
            removed.append(unconfirmed[i])

        for i in u_left:
            t = left[i]
            if t.score < self.det_thresh:
                continue
            t.activate(self.kf, fid, self.next_id)
            self.next_id += 1
            activated.append(t)

        for t in self.lost:
            if fid - t.frame_id > self.max_time_lost:
                t.state = REMOVED
                removed.append(t)

        tracked = [t for t in self.tracked if t.state == TRACKED]
        for t in activated + refound:
            if t not in tracked:
                tracked.append(t)
        self.lost = [t for t in self.lost if t not in tracked and t.state != REMOVED]
        for t in lost:
            if t not in self.lost:
                self.lost.append(t)
        self.tracked, self.lost = self.drop_duplicates(tracked, self.lost)
        return [t for t in self.tracked if t.activated]

    def drop_duplicates(self, a, b):
        cost = iou_distance(a, b)
        drop_a, drop_b = set(), set()
        for p, q in zip(*np.where(cost < 0.15)):
            if a[p].frame_id - a[p].start_frame > b[q].frame_id - b[q].start_frame:
                drop_b.add(q)
            else:
                drop_a.add(p)
        return ([t for i, t in enumerate(a) if i not in drop_a],
                [t for i, t in enumerate(b) if i not in drop_b])
