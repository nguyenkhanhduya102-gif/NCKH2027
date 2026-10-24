"""Va he so derating chiller."""
import numpy as np

COP_REF, X_REF, Y_REF = 2.96, 6.67, 35.0
EIRFT = (0.5961907, -0.0099493, 0.0007888, 0.0004506, 0.0004875, -0.0007623)
CAPFT = (1.0433825, 0.0407073, 0.0004506, -0.0041514, -0.0000886, -0.0003467)
X_VALID = (5.0, 10.0)
Y_VALID = (12.7, 51.67)

T_CHW_DIRECT = 6.67
T_GLYCOL_ICE = -5.0
T_AIR = 35.0


def biquad(c, x, y):
    return c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y


def cop_curve(x, y):
    return COP_REF / biquad(EIRFT, x, y) * biquad(EIRFT, X_REF, Y_REF)


def cop_carnot(x, y, eta, dT_e, dT_c):
    T_e = x - dT_e + 273.15
    T_c = y + dT_c + 273.15
    return eta * T_e / (T_c - T_e)


def fit_carnot(xs, ys, dT_e_fixed=None):
    """Khop (eta, dT_e, dT_c) voi duong cong tren luoi hop le. Neu dT_e_fixed -> chi khop eta, dT_c."""
    from scipy.optimize import least_squares
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    target = cop_curve(X, Y).ravel()

    def resid(p):
        if dT_e_fixed is None:
            eta, dT_e, dT_c = p
        else:
            eta, dT_c = p
            dT_e = dT_e_fixed
        return (cop_carnot(X, Y, eta, dT_e, dT_c).ravel() - target) / target

    if dT_e_fixed is None:
        p0, lb, ub = [0.4, 3.0, 12.0], [0.1, 0.3, 2.0], [0.9, 10.0, 30.0]
    else:
        p0, lb, ub = [0.4, 12.0], [0.1, 2.0], [0.9, 30.0]
    sol = least_squares(resid, p0, bounds=(lb, ub))
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    if dT_e_fixed is None:
        eta, dT_e, dT_c = sol.x
    else:
        eta, dT_c = sol.x
        dT_e = dT_e_fixed
    return float(eta), float(dT_e), float(dT_c), rms


def main():
    xs = np.linspace(X_VALID[0], X_VALID[1], 6)
    ys = np.array([25.0, 30.0, 35.0, 40.0])
    print("=" * 76)
    print("COP THEO CHE DO — hieu chuan phan suat Carnot tren duong cong chiller prototype")
    print("=" * 76)
    print(f"kiem chuan hoa: EIRFT(ref) = {biquad(EIRFT, X_REF, Y_REF):.4f} (phai ~1,0)")
    print(f"COP duong cong tai x=5..10 C, y=35 C: "
          + ", ".join(f"{cop_curve(x, 35.0):.2f}" for x in xs))
    slope = (cop_curve(10.0, 35.0) - cop_curve(5.0, 35.0)) / 5.0
    print(f"do doc COP theo nuoc ra trong dai hop le: {slope:+.3f} /K "
          f"({100*slope/cop_curve(X_REF, 35.0):+.1f} %/K)")

    eta, dTe, dTc, rms = fit_carnot(xs, ys)
    cop_ice = cop_carnot(T_GLYCOL_ICE, T_AIR, eta, dTe, dTc)
    cop_dir = cop_carnot(T_CHW_DIRECT, T_AIR, eta, dTe, dTc)
    print("\n--- (1) khop tu do: eta, dT_e, dT_c ---")
    print(f"eta = {eta:.3f} | dT_e = {dTe:.2f} K | dT_c = {dTc:.2f} K | RMS tuong doi {100*rms:.2f} %")
    print(f"COP truc tiep ({T_CHW_DIRECT} C): mo hinh {cop_dir:.3f} vs duong cong {cop_curve(T_CHW_DIRECT, T_AIR):.3f}")
    print(f"COP nap da ({T_GLYCOL_ICE} C, ngoai suy vat ly): {cop_ice:.3f} "
          f"-> ty le {cop_ice/cop_dir:.3f} ({100*(cop_ice/cop_dir-1):+.1f} %)")

    print("\n--- (2) quet do chenh tiep can bay hoi dT_e (khop lai eta, dT_c cho moi gia tri) ---")
    print(f"{'dT_e':>5} {'eta':>6} {'dT_c':>6} {'RMS%':>6} {'COP_ice':>8} {'ty le':>6}")
    rows = []
    for d in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]:
        e, _, c, r = fit_carnot(xs, ys, dT_e_fixed=d)
        ci = cop_carnot(T_GLYCOL_ICE, T_AIR, e, d, c)
        cd = cop_carnot(T_CHW_DIRECT, T_AIR, e, d, c)
        rows.append((d, e, c, r, ci, ci / cd))
        print(f"{d:5.1f} {e:6.3f} {c:6.2f} {100*r:6.2f} {ci:8.3f} {ci/cd:6.3f}")

    print("\n--- (3) doi chieu: ty le Carnot thuan, dT_e = 3 K, condenser 35 C + dT_c khop ---")
    r_pure = ((T_GLYCOL_ICE - 3 + 273.15) / (T_AIR + dTc - (T_GLYCOL_ICE - 3))) / \
             ((T_CHW_DIRECT - 3 + 273.15) / (T_AIR + dTc - (T_CHW_DIRECT - 3)))
    print(f"ty le COP_ice/COP_direct = {r_pure:.3f} -> COP_ice = {COP_REF * r_pure:.3f}")

    cap_slope = (biquad(CAPFT, 10.0, T_AIR) - biquad(CAPFT, 5.0, T_AIR)) / 5.0
    print("\n--- (4) derating cong suat chiller khi lam da ---")
    print(f"CAPFT trong dai hop le (5..10 C, y=35): {biquad(CAPFT, 5.0, T_AIR):.3f} .. "
          f"{biquad(CAPFT, 10.0, T_AIR):.3f} -> do doc {100*cap_slope:.2f} %/K")
    dT = X_REF - T_GLYCOL_ICE
    lin = 1.0 - cap_slope * dT
    print(f"ngoai suy TUYEN TINH {dT:.1f} K: he so {lin:.3f} — chi la bien duoi tham khao, khong dung")
    rho_ratio = (1 - 0.033) ** dT * ((T_GLYCOL_ICE - 3 + 273.15) ** -1) / ((X_REF - 3 + 273.15) ** -1)
    print(f"uoc luong mat do hoi hut (P_sat giam ~3,3 %/K, cung dT_e = 3 K): he so {rho_ratio:.3f}")
    print("-> de xuat he so derating 0,70 (giua hai uoc luong; thong le nganh 0,65-0,75), quet 0,6-0,8 o exp4")

    print("\n=== DE XUAT CHO env ===")
    print(f"COP_direct = {COP_REF:.2f} (prototype)  |  COP_charge = {cop_ice:.2f} "
          f"(Carnot hieu chuan, dT_e = {dTe:.1f} K)  |  chiller_ice_capacity_factor = 0.70")
    return rows


if __name__ == '__main__':
    main()
