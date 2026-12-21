"""Tsyganenko–Sitnov storm-time field, TS05.

Port of T04_s in TS04c.for (June 2006 corrections).
Original model © 2004 Nikolai A. Tsyganenko, USRA/NASA GSFC.
N. A. Tsyganenko and M. I. Sitnov (2005), JGR 110, A03208,
https://doi.org/10.1029/2004JA010798.
"""

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def ts05(parmod, ps, x, y, z):
    """Compute the external magnetic field in GSM coordinates.

    Parameters
    ----------
    parmod : array_like of shape (10,)
        Solar wind dynamic pressure (nPa), Dst or SYM-H (nT), IMF By
        and Bz (GSM, nT), and the six TS05 history variables W1 to W6.
    ps : float
        Geodipole tilt angle in radians.
    x, y, z : float
        GSM position in Earth radii. The model is valid sunward of x = -15.

    Returns
    -------
    bx, by, bz : float
        GSM components of the external field in nT.

    Notes
    -----
    For a NumPy row from a yearly OMNI_5m_with_TS05_variables file,
    use ``parmod = row[[16, 12, 5, 6, 17, 18, 19, 20, 21, 22]]`` and
    ``ps = row[15]``. The model applies the pressure correction to Dst.
    """
    if len(parmod) != 10:
        raise ValueError("Expected 10 TS05 parameters.")
    pdyn, dst, byimf, bzimf, w1, w2, w3, w4, w5, w6 = parmod
    pressure = pdyn / 2.0
    dst_star = 0.8 * dst - 13.0 * np.sqrt(np.float64(pdyn))
    a = _A
    scale = pressure ** a[22]
    imf = (0.0, a[19] * byimf, a[19] * bzimf)
    sigma = _magnetopause(ps, x, y, z, scale)
    s0, ds = 1.196, 0.005
    if sigma >= s0 + ds:
        return _combine(1.0, imf, -1.0, _dipole(ps, x, y, z))

    xx, yy, zz = x * scale, y * scale, z * scale
    shielding = _shield(_DIPOLE_SHIELD, ps, 0.0, xx, yy, zz)
    field = _combine(a[0] * scale**3, shielding, 1.0, imf)

    storm = max(20.0, -dst_star)
    shift1 = a[23] - a[24] / storm**0.37
    shift2 = a[25] - a[26] / storm**0.37
    thickness = a[35] * np.exp(-w1 / a[36]) + a[68]
    amp1 = a[1] + a[2] * pressure**a[20] + a[3] * _saturate(w1, a[38]) + a[4] * dst_star
    amp2 = a[5] + a[6] * pressure**a[21] + a[7] * _saturate(w2, a[39]) + a[8] * dst_star
    tail = _tail(ps, xx, yy, zz, thickness, shift1, shift2, amp1, amp2)
    field = _combine(1.0, field, 1.0, tail)

    sc_sy = a[27] * (20.0 / storm)**a[28] * scale
    sc_pr = a[29] * (20.0 / storm)**a[30] * scale
    src, prc = _ring_currents(ps, xx, yy, zz, sc_sy, sc_pr, a[37])
    amp_sy = a[9] + a[10] * _saturate(w3, a[40]) + a[11] * dst_star
    amp_pr = a[12] + a[13] * _saturate(w4, a[41]) + a[14] * dst_star
    field = _combine(1.0, field, 1.0, _combine(amp_sy, src, amp_pr, prc))

    # Only the first azimuthal harmonic of each Birkeland system enters TS05.
    k1 = a[31] * (storm / 20.0)**a[32]
    k2 = a[33] * (storm / 20.0)**a[34]
    r1 = _birkeland(ps, xx, yy, zz, k1, 1)
    r2 = _birkeland(ps, xx, yy, zz, k2, 2)
    amp_r1 = a[15] + a[16] * _saturate(w5, a[42])
    amp_r2 = a[17] + a[18] * _saturate(w6, a[43])
    field = _combine(1.0, field, 1.0, _combine(amp_r1, r1, amp_r2, r2))

    if sigma < s0 - ds:
        return field
    # Interpolate the total field through the magnetopause boundary layer.
    weight = 0.5 * (1.0 - (sigma - s0) / ds)
    outside = _combine(1.0, imf, -1.0, _dipole(ps, x, y, z))
    return _combine(weight, field, 1.0 - weight, outside)


@njit
def _combine(a, u, b, v):
    return a * u[0] + b * v[0], a * u[1] + b * v[1], a * u[2] + b * v[2]


@njit
def _saturate(w, limit):
    w = np.float64(w)
    return limit * w / np.sqrt(w**2 + limit**2)


@njit
def _magnetopause(ps, x, y, z, scale):
    """Ellipsoidal magnetopause coordinate in the unwarped frame."""
    r = np.sqrt(x*x + y*y + z*z)
    xs, zs = x, z
    sps = np.sin(ps)
    for _ in range(100):
        rh = 7.5 - 5.2 * (zs / r)**2
        s = sps / (1.0 + (r / rh)**3)**0.33333333
        c = np.sqrt(1.0 - s*s)
        old_x, old_z = xs, zs
        xs, zs = x*c - z*s, x*s + z*c
        if abs(xs - old_x) + abs(zs - old_z) <= 1e-6:
            break

    am = 34.586 / scale
    dx = max(0.0, am + xs - 3.4397 / scale)
    total = am**2 + y**2 + zs**2 + dx**2
    return np.sqrt((total + np.sqrt(total**2 - 4.0 * am**2 * dx**2)) / (2.0 * am**2))


@njit
def _dipole(ps, x, y, z):
    s, c = np.sin(ps), np.cos(ps)
    q = 30115.0 / np.sqrt(x*x + y*y + z*z)**5
    return (q * ((y*y + z*z - 2*x*x)*s - 3*z*x*c),
            -3*y*q * (x*s + z*c),
            q * ((x*x + y*y - 2*z*z)*c - 3*z*x*s))


@njit
def _shield(a, ps, offset, x, y, z):
    """Two sets of 3 by 3 Cartesian harmonics for magnetopause shielding."""
    dipole = len(a) == 50
    base = 36 if dipole else 72
    bx = by = bz = 0.0
    index = 0
    for m in range(2):
        angle = ps * a[base + 12 + m]
        s, c = np.sin(angle), np.cos(angle)
        xr, zr = x*c - z*s, x*s + z*c
        tilt = (1 + m) * np.cos(ps)
        for i in range(3):
            p = a[base + 6*m + i]
            cy, sy = np.cos(y / p), np.sin(y / p)
            for j in range(3):
                r = a[base + 6*m + 3 + j]
                cz, sz = np.cos(zr / r), np.sin(zr / r)
                k = np.sqrt(1.0 / p**2 + 1.0 / r**2)
                e = np.exp(k * xr)
                if m == 1:
                    e *= np.sin(ps)
                    fx = -k * e * cy * cz
                    fy = e * sy * cz / p
                    fz = e * cy * sz / r
                elif dipole and j == 2:
                    fx = -e * cy * (k*zr*cz + sz/r * (xr + 1.0/k))
                    fy = e * sy / p * (zr*cz + xr/r * sz/k)
                    fz = -e * cy * (cz * (1.0 + xr/r**2/k) - zr/r * sz)
                else:
                    fx = -k * e * cy * sz
                    fy = e * sy * sz / p
                    fz = -e * cy * cz / r
                if dipole:
                    coef = a[index] + tilt * a[index + 1]
                    index += 2
                else:
                    coef = (a[index] + offset * a[index + 1]
                            + tilt * (a[index + 2] + offset * a[index + 3]))
                    index += 4
                bx += coef * (fx*c + fz*s)
                by += coef * fy
                bz += coef * (fz*c - fx*s)
    return bx, by, bz


@njit
def _tail(ps, x, y, z, thickness, shift1, shift2, amp1, amp2):
    """Bend the warped tail sheet in the GSM x-z plane."""
    r = np.sqrt(x*x + y*y + z*z)
    rh = 7.5 - 5.2 * (z / r)**2
    drh_dz = -10.4 * z / r**2
    drh_dr = -drh_dz * z / r
    f = (1.0 + (r / rh)**3)**(-1.0 / 3.0)
    df_dr = -(r / rh)**2 * f**4 / rh
    df_dh = -r / rh * df_dr

    sps = np.sin(ps)
    s = sps * f
    c = np.sqrt(1.0 - s*s)
    xs, zs = x*c - z*s, x*s + z*c
    factor = sps / c * (df_dr + df_dh * drh_dr) / r
    px, py = factor * x, factor * y
    pz = factor * z + sps / c * df_dh * drh_dz
    xx, xy, xz = c - zs*px, -zs*py, -s - zs*pz
    zx, zy, zz = s + xs*px, xs*py, c + xs*pz

    bx, by, bz = _warped(sps, xs, y, zs, thickness, shift1, shift2, amp1, amp2)
    return (bx*zz - bz*xz + by*(xz*zy - xy*zz),
            by*(xx*zz - xz*zx),
            bz*xx - bx*zx + by*(zx*xy - xx*zy))


@njit
def _warped(sps, x, y, z, thickness, shift1, shift2, amp1, amp2):
    rho2 = y*y + z*z
    rho = np.sqrt(rho2)
    phi = np.arctan2(z, y) if rho else 0.0
    c, s = np.cos(phi), np.sin(phi)
    rr = rho / (rho2**2 + 20.0**4)
    angle = phi + 35.0 * rho2 * rr * c * sps
    dphi = 1.0 - 35.0 * rho2 * rr * s * sps
    drho = 35.0 * rr**2 * (3.0 * 20.0**4 - rho2**2) * c * sps
    cf, sf = np.cos(angle), np.sin(angle)
    ys, zs = rho * cf, rho * sf
    mode1 = _tail_mode(_TAIL1, x, ys, zs, thickness, shift1, 1.1, 6.0, 1.0)
    mode2 = _tail_mode(_TAIL2, x, ys, zs, thickness, shift2, 0.25, 4.0, 0.0)
    bx, by, bz = _combine(amp1, mode1, amp2, mode2)
    br = by*cf + bz*sf
    bp = -by*sf + bz*cf - rho * br * drho
    return bx*dphi, br*dphi*c - bp*s, br*dphi*s + bp*c


@njit
def _tail_mode(a, x, y, z, thickness, shift, scale, x0, delta):
    xs = (x - x0 - shift) * scale + 12.0 * (scale - 1.0)
    bx, by, bz = _tail_disk(xs, y*scale, z*scale, thickness*scale, delta)
    # Shield the disk with 25 Cartesian harmonics.
    index = 0
    for i in range(5):
        p = 1.0 / a[50 + i]
        cy, sy = np.cos(y*p), np.sin(y*p)
        for j in range(5):
            r = 1.0 / a[55 + j]
            k = np.sqrt(p*p + r*r)
            coef = (a[index] + a[index + 1]*shift) * np.exp(k*x)
            sz, cz = np.sin(z*r), np.cos(z*r)
            bx -= coef * k * cy * sz
            by += coef * p * sy * sz
            bz -= coef * r * cy * cz
            index += 2
    return bx, by, bz


@njit
def _tail_disk(x, y, z, thickness, delta):
    rho = np.sqrt(x*x + y*y)
    dx = delta * np.exp(x / 7.0)
    d = thickness + 4.7 * (y / 20.0)**2 + dx
    zeta = np.sqrt(z*z + d*d)
    # Only the radial combination x*d/dx + y*d/dy enters Bz.
    radial = d / zeta * (x * dx / 7.0 + 4.7 * y*y * 0.005)
    bx = by = bz = 0.0
    for i in range(5):
        b, h = _B[i], zeta + _C[i]
        s1 = np.sqrt((rho + b)**2 + h*h)
        s2 = np.sqrt((rho - b)**2 + h*h)
        total = s1 + s2
        root = np.sqrt(total**2 - (2*b)**2)
        potential = root / (s1 * s2 * total**2)
        common = total / root**2 - 2.0 / total
        da1 = potential * (common - 1.0 / s1) / s1
        da2 = potential * (common - 1.0 / s2) / s2
        da_drho = da1 * (rho + b) + da2 * (rho - b)
        da_dzeta = (da1 + da2) * h
        bx -= _F[i] * x * da_dzeta * z / zeta
        by -= _F[i] * y * da_dzeta * z / zeta
        bz += _F[i] * (2.0 * potential + rho * da_drho + radial * da_dzeta)
    return bx, by, bz


@njit
def _birkeland(ps, x, y, z, kappa, region):
    if region == 1:
        a, sh = _A11, _SH11
        dphi, width, offset = 0.055, 0.06, kappa - 1.1
    else:
        a, sh = _A21, _SH21
        dphi, width, offset = 0.030, 0.09, kappa - 1.0

    xs, ys, zs = x*kappa, y*kappa, z*kappa
    rho = np.sqrt(xs*xs + zs*zs)
    r = np.sqrt(xs*xs + ys*ys + zs*zs)
    phi = np.arctan2(-zs, xs) if rho else 0.0
    s, c = np.sin(phi), np.cos(phi)
    asym = dphi + 0.5 * 49.0 / 50.0 * (rho**2 - 1.0) / (49.0 + rho**2)
    u = (r - 1.0) / 10.0
    tilt = 0.9 * ps / (1.0 + u**3)**(1.0 / 3.0)
    angle = phi - asym * s - tilt
    dt = tilt * u**2 / (10.0 * r * (1.0 + u**3))
    dp = 1.0 - asym * c
    drho = -49.0 * rho * s / (49.0 + rho**2)**2 + dt * rho
    dy = dt * ys

    sa, ca = np.sin(angle), np.cos(angle)
    north = _one_cone(a, rho*ca, ys, -rho*sa, width)
    south = _one_cone(a, rho*ca, -ys, rho*sa, width)
    bx = north[0] - south[0]
    by = north[1] + south[1]
    bz = north[2] + south[2]
    br = bx*ca - bz*sa
    bp = -bx*sa - bz*ca - rho * (by*dy + br*drho)
    field = (br*dp*c - bp*s, by*dp, -br*dp*s - bp*c)
    return _combine(kappa, field, 1.0, _shield(sh, ps, offset, x, y, z))


@njit
def _cone_coordinates(a, r, theta):
    r2 = r*r
    rs = (r + a[1]/r + a[2]*r/np.sqrt(r2 + a[10]**2) + a[3]*r/(r2 + a[11]**2)
          + (a[4] + a[5]/r + a[6]*r/np.sqrt(r2 + a[12]**2) + a[7]*r/(r2 + a[13]**2)) * np.cos(theta)
          + (a[8]*r/np.sqrt(r2 + a[14]**2) + a[9]*r/(r2 + a[15]**2)**2) * np.cos(2*theta))
    ts = (theta + (a[16] + a[17]/r + a[18]/r2 + a[19]*r/np.sqrt(r2 + a[26]**2)) * np.sin(theta)
          + (a[20] + a[21]*r/np.sqrt(r2 + a[27]**2) + a[22]*r/(r2 + a[28]**2)) * np.sin(2*theta)
          + (a[23] + a[24]/r + a[25]*r/(r2 + a[29]**2)) * np.sin(3*theta))
    return rs, ts


@njit
def _one_cone(a, x, y, z, width):
    rho = np.sqrt(x*x + y*y)
    r = np.sqrt(x*x + y*y + z*z)
    theta = np.arctan2(rho, z)
    rs, ts = _cone_coordinates(a, r, theta)
    bt, bp = _fialcos(rs, ts, np.arctan2(y, x), a[30], width)

    step = 1e-6
    rp, tp = _cone_coordinates(a, r + step, theta)
    rm, tm = _cone_coordinates(a, r - step, theta)
    dr_dr, dt_dr = (rp - rm) / (2*step), (tp - tm) / (2*step)
    rp, tp = _cone_coordinates(a, r, theta + step)
    rm, tm = _cone_coordinates(a, r, theta - step)
    dr_dt, dt_dt = (rp - rm) / (2*step), (tp - tm) / (2*step)

    factor = rs / r * np.sin(ts) / np.sin(theta)
    br = -factor * bt * dr_dt / r
    bt = factor * bt * dr_dr
    bp *= rs / r * (dr_dr*dt_dt - dr_dt*dt_dr)
    be = (br*rho + bt*z) / r
    return (a[0] * (be*x - bp*y) / rho,
            a[0] * (be*y + bp*x) / rho,
            a[0] * (br*z - bt*rho) / r)


@njit
def _fialcos(r, theta, phi, theta0, width):
    """First harmonic of the conical field-aligned current sheet."""
    s = np.sin(theta)
    tg = s / (1.0 + np.cos(theta))
    if theta < theta0 - width:
        t = tg
        dt = t / s
    else:
        low = np.tan(0.5 * (theta0 - width))
        high = np.tan(0.5 * (theta0 + width))
        if theta < theta0 + width:
            t = (tg * (high - tg) + (tg**2 - low**3/tg) / 3.0) / (high - low)
            dt = 0.5 * (1.0 + tg**2) * (high - tg - (tg - low**3/tg**2) / 3.0) / (high - low)
        else:
            t = (high**3 - low**3) / (3.0 * (high - low) * tg)
            dt = -t / s
    return 800.0 * t * np.cos(phi) / (r*s), -800.0 * dt * np.sin(phi) / r


@njit
def _ring_currents(ps, x, y, z, sc_sy, sc_pr, phi):
    s, c = np.sin(ps), np.cos(ps)
    xt, zt = x*c - z*s, x*s + z*c
    bx, by, bz = _axisymmetric(xt/sc_sy, y/sc_sy, zt/sc_sy, False)
    src = (bx*c + bz*s, by, bz*c - bx*s)
    src = _combine(1.0, src, sc_sy**3, _shield(_C_SY, ps, sc_sy - 1.0, x, y, z))

    # The partial ring current also has a quadrupole rotated about the dipole axis.
    xp, yp, zp = xt/sc_pr, y/sc_pr, zt/sc_pr
    bx, by, bz = _axisymmetric(xp, yp, zp, True)
    sp, cp = np.sin(phi), np.cos(phi)
    qx, qy, qz = _quadrupole(xp*cp - yp*sp, xp*sp + yp*cp, zp)
    bx += qx*cp + qy*sp
    by += -qx*sp + qy*cp
    bz += qz
    prc = (bx*c + bz*s, by, bz*c - bx*s)
    prc = _combine(1.0, prc, sc_pr**3, _shield(_C_PR, ps, sc_pr - 1.0, x, y, z))
    return src, prc


@njit
def _axisymmetric(x, y, z, partial):
    """Curl of the azimuthal vector potential in the dipole frame."""
    r2 = x*x + y*y + z*z
    r = np.sqrt(r2)
    s, c = np.sqrt(x*x + y*y) / r, z / r
    d = 1e-4
    rp, rm = r + d, r - d
    if s < 0.01:
        # Linear continuation near the magnetic axis.
        st, ct = 0.01, 0.99994999875
        a = _potential(r, st, ct, partial) / st
        da = (rp * _potential(rp, st, ct, partial) - rm * _potential(rm, st, ct, partial)) / (2*d)
        f = z * (2*a - da) / (r*r2)
        return f*x, f*y, (2*a*c*c + da*s*s) / r

    theta = np.arctan2(s, c)
    sp, cp = np.sin(theta + d), np.cos(theta + d)
    sm, cm = np.sin(theta - d), np.cos(theta - d)
    br = (sp * _potential(r, sp, cp, partial) - sm * _potential(r, sm, cm, partial)) / (r*s*2*d)
    bt = (rm * _potential(rm, s, c, partial) - rp * _potential(rp, s, c, partial)) / (r*2*d)
    f = (br + bt*c/s) / r
    return f*x, f*y, br*c - bt*s


@njit
def _potential(r, s, c, partial):
    st, ct = (0.01, 0.99994999875) if s < 0.01 else (s, c)
    alpha, gamma = st**2 / r, ct / r**2
    if partial:
        a = _AP_PRC
        (p1, al1, dal1, beta1, dg1, p2, al2, dal2, beta2, dg2, beta3,
         p3, al3, dal3, beta4, dg3, beta5, q0, q1, al4, dal4, dg4,
         q2, al5, dal5, dg5, beta6, beta7) = a[6:]
        al = alpha * (
            1.0 + p1 * np.exp(-(gamma/dg1)**2) / (1.0 + ((alpha-al1)/dal1)**2)**beta1
            + p2 * (alpha-al2) / (1.0 + ((alpha-al2)/dal2)**2)**beta2 / (1.0 + (gamma/dg2)**2)**beta3
            + p3 * (alpha-al3)**2 / (1.0 + ((alpha-al3)/dal3)**2)**beta4 / (1.0 + (gamma/dg3)**2)**beta5
        )
        ga = gamma * (
            1.0 + q0 + q1 * (alpha-al4) * np.exp(-((alpha-al4)/dal4)**2 - (gamma/dg4)**2)
            + q2 * (alpha-al5) / (1.0 + ((alpha-al5)/dal5)**2)**beta6 / (1.0 + (gamma/dg5)**2)**beta7
        )
    else:
        a = _AP
        p1, r1, dr1, dla1, p2, r2, dr2, dla2, p3, r3, dr3 = a[6:]
        al = alpha * (1.0 + p1 * np.exp(-((r-r1)/dr1)**2 - (ct/dla1)**2)
                      + p2 * np.exp(-((r-r2)/dr2)**2 - (ct/dla2)**2)
                      + p3 * np.exp(-((r-r3)/dr3)**2))
        ga = gamma

    # Invert the deformed dipole coordinates.
    g2 = ga**2
    h = al**2 / 2.0
    q = (np.sqrt(64.0/27.0 * g2 + h**2) + h)**(1.0/3.0)
    root = g2**(1.0/3.0)
    u = max(0.0, q - 4.0 * root / (3.0*q))
    g = np.sqrt(u*u + 4.0*root)
    rs = 4.0 / ((np.sqrt(2.0*g - u) + np.sqrt(u)) * (g + u))
    cs = ga * rs**2
    rho, z = rs * np.sqrt(1.0 - cs**2), rs * cs
    value = a[0] * _loop(rho, z, a[2], a[3]) + a[1] * _loop(rho, z, a[4], a[5])
    return value * (s / st)


@njit
def _loop(rho, z, radius, width):
    """Current loop potential using approximations to elliptic integrals K and E."""
    k2 = 4.0 * radius * rho / ((radius + rho)**2 + z**2 + width**2)
    t = 1.0 - k2
    dl = np.log(1.0/t)
    elk = (1.38629436112 + t*(0.09666344259 + t*(0.03590092383 + t*(0.03742563713 + t*0.01451196212)))
           + dl*(0.5 + t*(0.12498593597 + t*(0.06880248576 + t*(0.03328355346 + t*0.00441787012)))))
    ele = (1.0 + t*(0.44325141463 + t*(0.0626060122 + t*(0.04757383546 + t*0.01736506451)))
           + dl*t*(0.2499836831 + t*(0.09200180037 + t*(0.04069697526 + t*0.00526449639))))
    return ((1.0 - 0.5*k2) * elk - ele) / (np.sqrt(k2) * np.sqrt(rho))


@njit
def _quadrupole(x, y, z):
    rho = np.sqrt(x*x + y*y)
    r = np.sqrt(x*x + y*y + z*z)
    s, c = rho / r, z / r
    st, ct = s, c
    if s <= 0.01:
        st, ct = 0.01, np.copysign(0.99994999875, z)
    theta = np.arctan2(st, ct)
    d = 1e-4
    br = _br_prc(r, st, ct)
    bt = _bt_prc(r, st, ct)
    dr = (_br_prc(r + d, st, ct) - _br_prc(r - d, st, ct)) / (2*d)
    dt = (_bt_prc(r, np.sin(theta + d), np.cos(theta + d))
          - _bt_prc(r, np.sin(theta - d), np.cos(theta - d))) / (2*d)
    f = r*dr + dt
    if s <= 0.01:
        return ((br * (x*x + 2*y*y) + f*y*y) / (r*st)**2 + bt*c,
                -(br + f)*x*y / (r*st)**2,
                (br*c/st - bt)*x/r)
    cp, sp = x/rho, y/rho
    return (s * (br + (br + f)*sp**2) + c*bt,
            -s*sp*cp * (br + f),
            (br*c - bt*s)*cp)


@njit
def _ffs(a, a0, da):
    sq1 = np.sqrt((a + a0)**2 + da**2)
    sq2 = np.sqrt((a - a0)**2 + da**2)
    fa = 2.0 / (sq1 + sq2)
    f = fa * a
    fs = 0.5 * (sq1 + sq2) / (sq1 * sq2) * (1.0 - f*f)
    return f, fa, fs


@njit
def _br_prc(r, s, c):
    a = _BR
    (k1, al1, dal1, b1, be1, k2, al2, dal2, b2, be2, k3, k4, al3, dal3, b3,
     be3, al4, dal4, dg1, al5, dal5, dg2, c1, c2, c3, al6, dal6, drm) = a[18:]
    alpha, gamma = s**2 / r, c / r**2
    d1 = _ffs(alpha, al1, dal1)[0]**k1 / ((r/b1)**be1 + 1.0)
    d3 = _ffs(alpha, al2, dal2)[2]**k2 / ((r/b2)**be2 + 1.0)
    d5 = alpha**k3 * _ffs(alpha, al3, dal3)[2]**k4 / ((r/b3)**be3 + 1.0)
    u = 1.0 / (1.0 + ((alpha-al4)/dal4)**2)
    v = 1.0 / (1.0 + ((alpha-al5)/dal5)**2)
    d7 = u / (1.0 + (gamma/dg1)**2)
    d11 = v / (1.0 + (gamma/dg2)**2)
    d18 = _ffs(alpha, al6, dal6)[2] / (1.0 + ((r-1.2)/drm)**2)
    return s*c * (
        (a[0] + a[1]*c**2)*d1 + (a[2] + a[3]*c**2)*d3 + (a[4] + a[5]*c**2)*d5
        + d7 * (a[6] + u*(a[7] + u*(a[8] + u*a[9])))
        + d11 * (a[10] + v*(a[11] + v*(a[12] + v*a[13])))
        + a[14]/(r**4 + c1**4) + a[15]*c**2/(r**4 + c2**4) + a[16]*c**4/(r**4 + c3**4)
        + a[17]*d18
    )


@njit
def _bt_prc(r, s, c):
    a = _BT
    (k1, al1, dal1, b1, be1, k2, al2, dal2, be2, k3, k4, al3, dal3, b3,
     be3, al4, dal4, dg1, al5, dal5, dg2, c1, c2, c3) = a[17:]
    alpha, gamma = s**2 / r, c / r**2
    d1 = _ffs(alpha, al1, dal1)[0]**k1 / ((r/b1)**be1 + 1.0)
    d3 = _ffs(alpha, al2, dal2)[1]**k2 / r**be2
    d5 = _ffs(alpha, al3, dal3)[2]**k3 * alpha**k4 / ((r/b3)**be3 + 1.0)
    u = 1.0 / (1.0 + ((alpha-al4)/dal4)**2)
    v = 1.0 / (1.0 + ((alpha-al5)/dal5)**2)
    d7 = u * _ffs(gamma, 0.0, dg1)[2]
    d11 = v / (1.0 + (gamma/dg2)**2)
    return (
        (a[0] + a[1]*c**2)*d1 + (a[2] + a[3]*c**2)*d3 + (a[4] + a[5]*c**2)*d5
        + d7 * (a[6] + u*(a[7] + u*(a[8] + u*a[9])))
        + d11 * (a[10] + v*(a[11] + v*(a[12] + v*a[13])))
        + a[14]/(r**4 + c1**2) + a[15]*c**2/(r**4 + c2**2) + a[16]*c**4/(r**4 + c3**2)
    )


# TS04c fit coefficients in the original DATA order.
_A = np.array([
    1.0, 5.44118, 0.891995, 9.09684, 0.0,
    -7.18972, 12.27, -4.89408, 0.0, 0.870536,
    1.36081, 0.0, 0.68865, 0.60233, 0.0,
    0.316346, 1.22728, -0.036362, -0.405821, 0.452536,
    0.755831, 0.215662, 0.152759, 5.96235, 23.2036,
    11.2994, 69.9596, 0.989596, -0.0132131, 0.985681,
    0.0344212, 1.02389, 0.207867, 1.5122, 0.0682715,
    1.84714, 1.76977, 1.3769, 0.69635, 0.34328,
    3.28846, 111.293, 5.82287, 4.39664, 0.383403,
    0.648176, 0.0318752, 0.581168, 1.1507, 0.843004,
    0.394732, 0.846509, 0.916555, 0.55092, 0.180725,
    0.898772, 0.387365, 2.26596, 1.29123, 0.436819,
    1.28211, 1.33199, 0.405553, 1.6229, 0.699074,
    1.26131, 2.42297, 0.537116, 0.619441,
])

_DIPOLE_SHIELD = np.array([
    -901.2327248, 895.8011176, 817.6208321, -845.5880889, -83.73539535,
    86.58542841, 336.8781402, -329.3619944, -311.294712, 308.6011161,
    31.94469304, -31.30824526, 125.8739681, -372.3384278, -235.4720434,
    286.7594095, 21.86305585, -27.42344605, -150.4874688, 2.669338538,
    1.395023949, -0.5540427503, -56.85224007, 3.681827033, -43.48705106,
    5.103131905, 1.073551279, -0.6673083508, 12.21404266, 4.177465543,
    5.799964188, -0.3977802319, -1.044652977, 0.570356001, 3.536082962,
    -3.222069852, 9.620648151, 6.082014949, 27.75216226, 12.44199571,
    5.122226936, 6.982039615, 20.12149582, 6.150973118, 4.663639687,
    15.73319647, 2.303504968, 5.840511214, 0.08385953499, 0.3477844929,
])

_TAIL1 = np.array([
    -25.45869857, 57.3589908, 317.5501869, -2.626756717, -93.38053698,
    -199.6467926, -858.8129729, 34.09192395, 845.4214929, -29.07463068,
    47.10678547, -128.9797943, -781.7512093, 6.165038619, 167.8905046,
    492.068041, 1654.724031, -46.7733792, -1635.922669, 40.86186772,
    -0.1349775602, -0.09661991179, -0.1662302354, 0.002810467517, 0.2487355077,
    0.1025565237, -14.41750229, -0.8185333989, 11.07693629, 0.7569503173,
    -9.655264745, 112.2446542, 777.5948964, -5.745008536, -83.03921993,
    -490.2278695, -1155.004209, 39.0802332, 1172.780574, -39.44349797,
    -14.07211198, -40.41201127, -313.2277343, 2.203920979, 8.232835341,
    197.7065115, 391.2733948, -18.57424451, -437.2779053, 23.04976898,
    11.75673963, 13.60497313, 4.69192706, 18.20923547, 27.59044809,
    6.677425469, 1.398283308, 2.839005878, 31.24817706, 24.53577264,
])

_TAIL2 = np.array([
    -287187.1962, 4970.499233, 410490.1952, -1347.839052, -386370.324,
    3317.98375, -143462.3895, 5706.513767, 171176.2904, 250.888275,
    -506570.8891, 5733.592632, 397975.5842, 9771.762168, -941834.2436,
    7990.97526, 54313.10318, 447.538806, 528046.3449, 12751.04453,
    -21920.98301, -21.05075617, 31971.07875, 3012.641612, -301822.9103,
    -3601.107387, 1797.577552, -6.315855803, 142578.8406, 13161.9364,
    804184.841, -14168.99698, -851926.636, -1890.885671, 972475.6869,
    -8571.862853, 26432.49197, -2554.752298, -482308.3431, -4391.473324,
    105155.916, -1134.62205, -74353.53091, -5382.670711, 695055.0788,
    -916.3365144, -12111.06667, 67.20923358, -367200.9285, -21414.14421,
    14.75567902, 20.7563819, 59.78601609, 16.86431444, 32.58482365,
    23.69472951, 17.24977936, 13.64902647, 68.40989058, 11.67828167,
])

_F = np.array([
    -71.09346626, -1014.308601, -1272.939359, -3224.935936, -44546.86232,
])

_B = np.array([
    10.90101242, 12.68393898, 13.51791954, 14.86775017, 15.12306404,
])

_C = np.array([
    0.7954069972, 0.6716601849, 1.174866319, 2.56524992, 10.0198679,
])

_SH11 = np.array([
    46488.84663, -15541.95244, -23210.09824, -32625.03856, -109894.4551,
    -71415.32808, 58168.94612, 55564.87578, -22890.60626, -6056.763968,
    5091.3681, 239.7001538, -13899.49253, 4648.016991, 6971.310672,
    9699.351891, 32633.34599, 21028.48811, -17395.9619, -16461.11037,
    7447.621471, 2528.844345, -1934.094784, -588.3108359, -32588.88216,
    10894.11453, 16238.25044, 22925.60557, 77251.11274, 50375.97787,
    -40763.78048, -39088.6066, 15546.53559, 3559.617561, -3187.730438,
    309.1487975, 88.22153914, -243.0721938, -63.63543051, 191.1109142,
    69.94451996, -187.9539415, -49.89923833, 104.0902848, -120.2459738,
    253.5572433, 89.25456949, -205.6516252, -44.93654156, 124.7026309,
    32.53005523, -98.85321751, -36.51904756, 98.8824169, 24.88493459,
    -55.04058524, 61.14493565, -128.4224895, -45.3502346, 105.0548704,
    -43.66748755, 119.3284161, 31.38442798, -92.87946767, -33.52716686,
    89.98992001, 25.87341323, -48.86305045, 59.69362881, -126.5353789,
    -44.39474251, 101.5196856, 59.41537992, 41.18892281, 80.861012,
    3.066809418, 7.893523804, 30.56212082, 10.36861082, 8.222335945,
    19.97575641, 2.050148531, 4.992657093, 2.300564232, 0.2256245602,
    -0.05841594319,
])

_SH21 = np.array([
    162294.6224, 503885.1125, -27057.67122, -531450.1339, 84747.05678,
    -237142.1712, 84133.6149, 259530.0402, 69196.0516, -189093.5264,
    -19278.55134, 195724.5034, -263082.6367, -818899.6923, 43061.10073,
    863506.6932, -139707.9428, 389984.885, -135167.5555, -426286.9206,
    -109504.0387, 295258.3531, 30415.07087, -305502.9405, 100785.34,
    315010.9567, -15999.50673, -332052.2548, 54964.34639, -152808.375,
    51024.67566, 166720.0603, 40389.67945, -106257.7272, -11126.14442,
    109876.2047, 2.978695024, 558.6019011, 2.685592939, -338.000473,
    -81.9972409, -444.1102659, 89.44617716, 212.0849592, -32.58562625,
    -982.7336105, -35.10860935, 567.8931751, -1.917212423, -260.2023543,
    -1.023821735, 157.5533477, 23.00200055, 232.0603673, -36.79100036,
    -111.9110936, 18.05429984, 447.0481, 15.10187415, -258.7297813,
    -1.032340149, -298.6402478, -1.676201415, 180.5856487, 64.52313024,
    209.0160857, -53.8557401, -98.5216429, 14.35891214, 536.7666279,
    20.09318806, -309.734953, 58.54144539, 67.4522685, 97.92374406,
    4.75244976, 10.46824379, 32.9185611, 12.05124381, 9.962933904,
    15.91258637, 1.804233877, 6.578149088, 2.515223491, 0.1930034238,
    -0.02261109942,
])

_A11 = np.array([
    0.161806835, -0.1797957553, 2.999642482, -0.9322708978, -0.681105976,
    0.2099057262, -8.358815746, -14.8603355, 0.3838362986, -16.30945494,
    4.537022847, 2.685836007, 27.97833029, 6.330871059, 1.876532361,
    18.95619213, 0.96515281, 0.4217195118, -0.0895777002, -1.823555887,
    0.7457045438, -0.5785916524, -1.010200918, 0.01112389357, 0.09572927448,
    -0.3599292276, 8.713700514, 0.9763932955, 3.834602998, 2.492118385,
    0.7113544659,
])

_A21 = np.array([
    0.1278764024, -0.2320034273, 1.805623266, -32.3724144, -0.9931490648,
    0.317508563, -2.492465814, -16.21600096, 0.2695393416, -6.752691265,
    3.971794901, 14.54477563, 41.10158386, 7.91288973, 1.258297372,
    9.583547721, 1.014141963, 0.5104134759, -0.1790430468, -1.756358428,
    0.7561986717, -0.6775248254, -0.0401401642, 0.01446794851, 0.1200521731,
    -0.2203584559, 4.50896385, 0.8221623576, 1.77993373, 1.102649543,
    0.886788002,
])

_C_SY = np.array([
    -957.25349, -817.5450246, 583.2991249, 758.856827, 13.17029064,
    68.94173502, -15.29764089, -53.4315159, 27.34311724, 149.5252826,
    -11.00696044, -179.7031814, 953.0914774, 817.2340042, -581.0791366,
    -757.5387665, -13.10602697, -68.58155678, 15.22447386, 53.15535633,
    -27.07982637, -149.1413391, 10.91433279, 179.3251739, -6.028703251,
    1.303196101, -1.345909343, -1.13829633, -0.06642634348, -0.3795246458,
    0.07487833559, 0.2891156371, -0.5506314391, -0.4443105812, 0.2273682152,
    0.01086886655, -9.130025352, 1.11868484, 1.110838825, 0.1219761512,
    -0.06263009645, -0.1896093743, 0.03434321042, 0.01523060688, -0.4913171541,
    -0.2264814165, -0.04791374574, 0.1981955976, -68.3267814, -48.72036263,
    14.03247808, 16.56233733, 2.369921099, 6.200577111, -1.41584125,
    -0.8184867835, -3.401307527, -8.490692287, 3.217860767, -9.037752107,
    66.09298105, 48.23198578, -13.67277141, -16.27028909, -2.309299411,
    -6.016572391, 1.381468849, 0.7935312553, 3.436934845, 8.260038635,
    -3.136213782, 8.833214943, 8.041075485, 8.024818618, 35.54861873,
    12.55415215, 1.738167799, 3.721685353, 23.06768025, 6.871230562,
    6.806229878, 21.35990364, 1.687412298, 3.500885177, 0.3498952546,
    0.6595919814,
])

_C_PR = np.array([
    -64820.58481, -63965.62048, 66267.93413, 135049.7504, -36.56316878,
    124.6614669, 56.75637955, -87.56841077, 5848.631425, 4981.097722,
    -6233.712207, -10986.40188, 68716.52057, 65682.69473, -69673.32198,
    -138829.3568, 43.45817708, -117.9565488, -62.14836263, 79.83651604,
    -6211.451069, -5151.633113, 6544.481271, 11353.03491, 23.72352603,
    -256.4846331, 25.77629189, 145.2377187, -4.472639098, -3.554312754,
    2.936973114, 2.682302576, 2.728979958, 26.43396781, -9.312348296,
    -29.65427726, -247.5855336, -206.9111326, 74.25277664, 106.4069993,
    15.45391072, 16.35943569, -5.96517775, -6.0794517, 115.6748385,
    -35.27377307, -32.28763497, -32.53122151, 93.7440931, 84.25677504,
    -29.23010465, -43.79485175, -6.434679514, -6.620247951, 2.443524317,
    2.266538956, -43.82903825, 6.904117876, 12.24289401, 17.62014361,
    152.3078796, 124.5505289, -44.5869029, -63.0238241, -8.999368955,
    -9.693774119, 3.510930306, 3.770949738, -77.96705716, 22.07730961,
    20.46491655, 18.67728847, 9.451290614, 9.313661792, 644.762097,
    418.2515954, 7.183754387, 35.62128817, 19.43180682, 39.57218411,
    15.69384715, 7.123215241, 2.300635346, 21.90881131, -0.0177583937,
    0.399634671,
])

_AP = np.array([
    -456.5289941, 375.9055332, 4.27468495, 2.439528329, 3.367557287,
    3.146382545, -0.2291904607, 3.74606474, 1.508802177, 0.5873525737,
    0.1556236119, 4.993638842, 3.324180497, 0.4368407663, 0.1855957207,
    2.969226745, 2.243367377,
])

_AP_PRC = np.array([
    -80.11202281, 12.58246758, 6.560486035, 1.930711037, 3.827208119,
    0.7789990504, 0.3058309043, 0.1817139853, 0.1257532909, 3.422509402,
    0.04742939676, -4.800458958, -0.02845643596, 0.2188114228, 2.545944574,
    0.00813272793, 0.35868244, 103.1601001, -0.00764731187, 0.1046487459,
    2.958863546, 0.01172314188, 0.4382872938, 0.0113490815, 14.51339943,
    0.2647095287, 0.07091230197, 0.01512963586, 6.861329631, 0.1677400816,
    0.04433648846, 0.05553741389, 0.7665599464, 0.7277854652,
])

_BR = np.array([
    -21.2666329, 32.24527521, -6.062894078, 7.515660734, 233.7341288,
    -227.1195714, 8.483233889, 16.80642754, -24.63534184, 9.067120578,
    -1.052686913, -12.08384538, 18.61969572, -12.71686069, 47017.35679,
    -50646.71204, 7746.058231, 1.531069371, 2.318824273, 0.1417519429,
    0.00638801311, 5.303934488, 4.213397467, 0.7955534018, 0.1401142771,
    0.02306094179, 3.462235072, 2.56874301, 3.477425908, 1.92215511,
    0.1485233485, 0.02319676273, 7.830223587, 8.492933868, 0.1295221828,
    0.01753008801, 0.01125504083, 0.1811846095, 0.04841237481, 0.01981805097,
    6.557801891, 6.348576071, 5.744436687, 0.2265212965, 0.1301957209,
    0.5654023158,
])

_BT = np.array([
    12.74640393, -7.516393516, -5.476233865, 3.212704645, -59.10926169,
    46.62198189, -0.01644280062, 0.1234229112, -0.08579198697, 0.01321366966,
    0.8970494003, 9.136186247, -38.19301215, 21.73775846, -410.0783424,
    -69.9083269, -848.854344, 1.243288286, 0.207172136, 0.05030555417,
    7.471332374, 3.180533613, 1.376743507, 0.1568504222, 0.02092910682,
    1.985148197, 0.315713994, 1.056309517, 0.1701395257, 0.101987007,
    6.293740981, 5.671824276, 0.1280772299, 0.02189060799, 0.0104069608,
    0.1648265607, 0.04701592613, 0.01526400086, 12.88384229, 3.361775101,
    23.44173897,
])
