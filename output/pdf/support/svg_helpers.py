# SVG diagrams for the defense prep page. Colors come from page CSS classes.
HEAD = '<svg viewBox="0 0 %d %d" role="img" aria-label="%s" xmlns="http://www.w3.org/2000/svg">'
_n = [0]

def svg(w, h, label, body):
    _n[0] += 1
    k = f"ar{_n[0]}"
    defs = f'<defs><marker id="{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#7a8591"/></marker></defs>'
    return HEAD % (w, h, label) + defs + body.replace("url(#ar)", f"url(#{k})") + '</svg>'

def box(x, y, w, h, t, sub=None, cls="bx", fs=13):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" class="{cls}"/>'
    if sub:
        s += f'<text x="{x+w/2}" y="{y+h/2-4}" class="tx" font-size="{fs}" text-anchor="middle" font-weight="600">{t}</text>'
        s += f'<text x="{x+w/2}" y="{y+h/2+13}" class="tx2" font-size="{fs-2}" text-anchor="middle">{sub}</text>'
    else:
        s += f'<text x="{x+w/2}" y="{y+h/2+4}" class="tx" font-size="{fs}" text-anchor="middle" font-weight="600">{t}</text>'
    return s

def arrow(x1, y1, x2, y2, label=None, dashed=False, lx=None, ly=None, anchor="middle"):
    d = ' stroke-dasharray="5 4"' if dashed else ''
    s = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="ln"{d} marker-end="url(#ar)"/>'
    if label:
        s += f'<text x="{lx if lx is not None else (x1+x2)/2}" y="{ly if ly is not None else (y1+y2)/2-5}" class="tx2" font-size="11.5" text-anchor="{anchor}">{label}</text>'
    return s

def text(x, y, t, cls="tx", fs=13, anchor="start", weight=""):
    w = f' font-weight="{weight}"' if weight else ''
    return f'<text x="{x}" y="{y}" class="{cls}" font-size="{fs}" text-anchor="{anchor}"{w}>{t}</text>'

def hbars(title, rows, maxv=100, unit="%"):
    """rows: (label, value, cls)"""
    h = 36 + 30 * len(rows)
    out = [text(10, 20, title, "tx", 14, weight="600")]
    for i, (lab, v, cls) in enumerate(rows):
        y = 34 + 30 * i
        out.append(text(150, y + 15, lab, "tx", 13, "end"))
        out.append(f'<rect x="158" y="{y}" width="{300*v/maxv:.1f}" height="21" rx="3" class="{cls}"/>')
        out.append(text(158 + 300 * v / maxv + 6, y + 15, f"{v:g}{unit}", "tx", 13, weight="600"))
    return svg(520, h, title, "".join(out))

def p1_loop():
    b = [box(20, 60, 150, 70, "Agent", "DQN / TD3 / SAC"),
         box(330, 60, 170, 70, "SheepDog env", "boids flock, pen, obstacles", "bx2"),
         arrow(170, 80, 330, 80, "action: 8 dir + bark  |  (vx, vy, bark)", False, 250, 72),
         arrow(330, 112, 170, 112, "obs (15) , reward , done", False, 250, 128),
         box(20, 160, 150, 46, "Replay buffer", "(s, a, r, s', d)", "bx3", 12),
         arrow(95, 130, 95, 160, "store"),
         text(330, 168, "frame skip 2: one decision = 2 ticks", "tx2", 12),
         text(330, 186, "episode = up to 500 decisions", "tx2", 12),
         text(330, 204, "d = 1 only when all sheep are penned or lost", "tx2", 12)]
    return svg(520, 225, "Agent environment loop of SheepDog", "".join(b))

def p1_flow():
    xs = [10, 140, 280, 410]
    b = [box(10, 20, 110, 52, "env.step", "a to (s', r, d)"),
         box(140, 20, 120, 52, "store", "replay (uniform or PER)", "bx3", 13),
         box(280, 20, 110, 52, "sample", "batch 128 / 256"),
         box(410, 20, 100, 52, "update", "1 per env step"),
         arrow(120, 46, 140, 46), arrow(260, 46, 280, 46), arrow(390, 46, 410, 46),
         box(140, 100, 160, 54, "critic(s)", "y = r + g(1-d)(...)", "bx2", 13),
         box(320, 100, 190, 54, "actor / epsilon", "TD3 delayed, SAC every step", "bx2", 13),
         arrow(460, 72, 400, 100), arrow(460, 72, 220, 100),
         box(140, 180, 160, 44, "targets", "soft tau 0.005 / hard 1000", "bx4", 12),
         arrow(220, 154, 220, 180),
         text(10, 110, "warm-up", "tx", 13, weight="600"), text(10, 128, "10,000 random", "tx2", 12), text(10, 144, "steps first", "tx2", 12),
         text(320, 190, "evaluate every 10,000 steps", "tx2", 12), text(320, 208, "on 10 fixed seeds", "tx2", 12)]
    return svg(520, 240, "Training flow", "".join(b))

def p1_nets():
    b = [text(130, 20, "DQN", "tx", 14, "middle", "700"), text(390, 20, "TD3", "tx", 14, "middle", "700"), text(650, 20, "SAC", "tx", 14, "middle", "700")]
    # DQN
    b += [box(30, 40, 200, 40, "obs (15)", None, "bx3", 12), arrow(130, 80, 130, 98),
          box(30, 98, 200, 44, "MLP 256 - 256, ReLU", None, "bx", 12), arrow(130, 142, 130, 160),
          box(30, 160, 200, 40, "9 Q-values", "Dueling: V + A - mean A", "bx2", 12),
          box(30, 220, 200, 36, "target copy, hard every 1000", None, "bx4", 12),
          text(130, 280, "loss: Huber(y - Q(s,a))", "tx2", 12, "middle"), text(130, 298, "Double: online selects, target evaluates", "tx2", 12, "middle")]
    # TD3
    b += [box(290, 40, 90, 40, "obs (15)", None, "bx3", 12), box(390, 40, 110, 40, "obs + action", None, "bx3", 12),
          arrow(335, 80, 335, 98), arrow(445, 80, 445, 98),
          box(290, 98, 90, 44, "actor MLP", "256 - 256", "bx", 12), box(390, 98, 110, 44, "2 critics", "256 - 256", "bx", 12),
          arrow(335, 142, 335, 160), arrow(445, 142, 445, 160),
          box(290, 160, 90, 40, "tanh, 3 dims", None, "bx2", 11), box(390, 160, 110, 40, "Q1, Q2 (scalar)", None, "bx2", 12),
          box(290, 220, 210, 36, "3 target copies, soft tau 0.005", None, "bx4", 12),
          text(395, 280, "y = r + g(1-d) min(Q1', Q2'), smoothed a'", "tx2", 12, "middle"), text(395, 298, "actor: -Q1(s, mu(s)) every 2 steps", "tx2", 12, "middle")]
    # SAC
    b += [box(550, 40, 90, 40, "obs (15)", None, "bx3", 12), box(650, 40, 110, 40, "obs + action", None, "bx3", 12),
          arrow(595, 80, 595, 98), arrow(705, 80, 705, 98),
          box(550, 98, 90, 44, "actor MLP", "256 - 256", "bx", 12), box(650, 98, 110, 44, "2 critics", "256 - 256", "bx", 12),
          arrow(595, 142, 595, 160), arrow(705, 142, 705, 160),
          box(550, 160, 90, 40, "mean, log std", "tanh(m + s*xi)", "bx2", 11), box(650, 160, 110, 40, "Q1, Q2 (scalar)", None, "bx2", 12),
          box(550, 220, 210, 36, "2 target critics + learned alpha", None, "bx4", 12),
          text(655, 280, "y = r + g(1-d)(min Q' - alpha log pi(a'|s'))", "tx2", 12, "middle"), text(655, 298, "actor: alpha log pi - min Q (reparameterized)", "tx2", 12, "middle")]
    return svg(790, 312, "Network architectures of DQN, TD3 and SAC", "".join(b))

def boids():
    b = []
    # dog
    b.append('<circle cx="70" cy="110" r="12" class="dog"/>' + text(70, 140, "dog", "tx2", 12, "middle"))
    # sheep i
    b.append('<circle cx="250" cy="110" r="10" class="sh"/>' + text(250, 94, "sheep i", "tx", 12, "middle", "600"))
    # neighbours
    for (x, y) in [(310, 70), (330, 150), (290, 170)]:
        b.append(f'<circle cx="{x}" cy="{y}" r="8" class="sh2"/>')
    b.append(arrow(262, 110, 336, 110, "flee from dog", False, 300, 104))
    b.append(arrow(246, 118, 296, 164, None))
    b.append(text(236, 188, "cohesion to 6 nearest", "tx2", 12, "end"))
    b.append(arrow(238, 104, 190, 80, "separation", False, 196, 70))
    b.append(text(410, 60, "acc = flee + cohesion + separation", "tx", 13))
    b.append(text(410, 80, "      + alignment + walls + noise", "tx", 13))
    b.append(text(410, 106, "v = 0.8 v + acc,  speed-clipped", "tx2", 12.5))
    b.append(text(410, 132, "fear = clip(1 - d / (R (1 + 0.6 bark)), 0, 1)", "tx2", 12.5))
    b.append(text(410, 152, "cohesion weight = 0.02 + 0.9 fear", "tx2", 12.5))
    b.append(text(410, 172, "(scared sheep bunch together)", "tx2", 12.5))
    return svg(720, 200, "Boids forces on one sheep", "".join(b))

def p2_loop():
    b = [box(10, 20, 120, 54, "MuJoCo sim", "Allegro hand + object"), box(160, 20, 120, 54, "2 cameras", "palm + side, RGB-D", "bx2"),
         box(310, 20, 130, 54, "Mask + 3-D", "colour threshold, back-project", "bx2", 12), box(470, 20, 130, 54, "Detector D0/D1/D2", "p per fingertip", "bx2", 12),
         box(630, 20, 130, 54, "Confirmation", "K=3 on, M=3 off", "bx3"),
         arrow(130, 47, 160, 47), arrow(280, 47, 310, 47), arrow(440, 47, 470, 47), arrow(600, 47, 630, 47),
         box(630, 130, 130, 54, "Agent", "SAC / TD3 / PPO", "bx"),
         arrow(695, 74, 695, 130, "confirmed contact", False, 760, 108, "end"),
         box(310, 130, 170, 54, "Action", "synergies (2 or 4) or 16 joints", "bx4", 12),
         arrow(630, 157, 480, 157, "a_t"), arrow(310, 157, 70, 157), arrow(70, 157, 70, 74, "joint targets, 20 Hz", False, 76, 118, "start"),
         box(160, 200, 320, 40, "Ground-truth contact (force > 0.2 N)", None, "bx5", 13),
         text(170, 262, "used only for detector labels, evaluation and the M0 baseline", "tx2", 12)]
    return svg(780, 275, "VisuoGrasp closed loop", "".join(b))

def hysteresis():
    import math
    pts = []
    probs = [0.1, 0.15, 0.6, 0.4, 0.7, 0.8, 0.75, 0.85, 0.5, 0.2, 0.25, 0.1, 0.1, 0.05]
    x0, w, y0, hgt = 95, 34, 40, 120
    for i, p in enumerate(probs):
        pts.append(f"{x0 + i * w},{y0 + hgt * (1 - p):.1f}")
    b = [f'<line x1="{x0}" y1="{y0 + hgt * 0.5}" x2="{x0 + 13 * w}" y2="{y0 + hgt * 0.5}" class="ln" stroke-dasharray="4 4"/>',
         f'<line x1="{x0}" y1="{y0 + hgt * 0.7}" x2="{x0 + 13 * w}" y2="{y0 + hgt * 0.7}" class="ln" stroke-dasharray="4 4"/>',
         text(x0 - 6, y0 + hgt * 0.5 + 4, "0.5", "tx2", 12, "end"), text(x0 - 6, y0 + hgt * 0.7 + 4, "0.3", "tx2", 12, "end"),
         f'<polyline points="{" ".join(pts)}" fill="none" class="pl" stroke-width="2.5"/>']
    for i, p in enumerate(probs):
        b.append(f'<circle cx="{x0 + i * w}" cy="{y0 + hgt * (1 - p):.1f}" r="3.5" class="pt"/>')
    # confirmed state: on from frame 6 (3rd consecutive >0.5: frames 4,5,6) until 3 consecutive <0.3: frames 9,10,11 -> off at 11
    ys = y0 + hgt + 36
    b.append(f'<line x1="{x0}" y1="{ys + 22}" x2="{x0 + 13 * w}" y2="{ys + 22}" class="ln"/>')
    b.append(f'<rect x="{x0 + 6 * w}" y="{ys}" width="{5 * w}" height="22" class="on"/>')
    b.append(text(x0 - 6, ys + 16, "confirmed", "tx2", 12, "end"))
    b.append(text(x0 + 6 * w + 5 * w / 2, ys + 16, "ON", "tx", 12, "middle", "700"))
    b.append(text(x0 + 4 * w, y0 + 4, "frames 4, 5, 6 above 0.5: ON at frame 6", "tx2", 12))
    b.append(text(x0 + 8 * w, y0 + 24, "frames 9, 10, 11 below 0.3: OFF at 11", "tx2", 12))
    b.append(text(x0 + 6.5 * w, ys + 48, "frame (20 Hz)", "tx2", 12, "middle"))
    b.append(text(10, 18, "detector probability p", "tx", 13, weight="600"))
    return svg(600, ys + 56, "Confirmation with hysteresis", "".join(b))

def detnet():
    b = [box(10, 20, 150, 46, "patch 10 x 24 x 24", "RGB, mask, depth rel. to pad", "bx3", 12),
         box(10, 100, 150, 46, "9 scalars x hist", "D0 gaps, p, visibility, tracking err.", "bx3", 11),
         box(190, 20, 130, 46, "conv 32, pool", "24 to 12", "bx", 12),
         box(340, 20, 130, 46, "conv 64, pool", "12 to 6", "bx", 12),
         box(490, 20, 130, 46, "conv 64, FC 128", "6x6x64 = 2304 in", "bx", 12),
         box(190, 100, 130, 46, "FC 64, ReLU", None, "bx", 12),
         arrow(160, 43, 190, 43), arrow(320, 43, 340, 43), arrow(470, 43, 490, 43), arrow(160, 123, 190, 123),
         box(520, 100, 100, 46, "concat 192", None, "bx2", 12),
         arrow(555, 66, 560, 100), arrow(320, 123, 520, 123),
         box(520, 175, 100, 40, "FC 64, FC 1", "logit", "bx2", 12), arrow(570, 146, 570, 175),
         text(10, 190, "hist = 1 for D1; 5 frames for D2", "tx2", 12),
         text(10, 208, "loss: BCE with positive weight, label = force > 0.2 N", "tx2", 12),
         text(10, 226, "about 360k parameters; one forward pass per fingertip", "tx2", 12)]
    return svg(640, 240, "Detector network", "".join(b))

def synergies():
    b = [text(10, 20, "Same hand, three action spaces", "tx", 14, weight="600")]
    rows = [("16 joint deltas", "policy outputs 16 numbers", 0, "bad"), ("synergy-4", "pre-shape, finger close, thumb close, curl", 21, "bx2"), ("synergy-2", "pre-shape + one coupled close", 49, "good")]
    for i, (n, d, v, c) in enumerate(rows):
        y = 40 + 62 * i
        b.append(box(10, y, 150, 46, n, None, "bx", 13))
        b.append(arrow(160, y + 23, 210, y + 23))
        b.append(text(220, y + 18, d, "tx2", 12.5))
        b.append(f'<rect x="220" y="{y+26}" width="{max(v*4,2)}" height="14" rx="3" class="{"b0" if v==0 else ("b1" if v<30 else "b2")}"/>')
        b.append(text(226 + max(v * 4, 2), y + 38, f"{v}% success", "tx", 12.5, weight="600"))
    b.append(text(10, 236, "q_target = q_open + s1 b_pre + s2 (b_fclose + b_tclose)   (synergy-2)", "tx2", 12.5))
    return svg(560, 250, "Action spaces compared", "".join(b))
