"""Lab answer, chapter 6: add the drift method (FPP3 sec. 5.2) as a sixth baseline and score it with the
WB3.6-b scorer, on the synthetic series and on the IMS bearing-1 RMS, under exactly the protocol of the
other forecasters. Second part: a local drift over the last 36 records (six hours) on the IMS series. Run after wb3_6_a_baselines.py: python lab_answer_wb3_6.py."""
import forecast6 as F


def main():
    S = F.make_series()
    rows = F.rolling(S, {"drift": F.f_drift}, F.ORIGINS, F.H)
    F.add_intervals(rows, S, F.N_CAL)
    base = F.read_csv(F.HERE / "expected" / "baselines_syn.csv")
    test = F.ORIGINS[F.N_CAL:]
    print("protocol:", F.check_protocol([r for r in rows if "lo" in r], S, test, F.H) or "passes")
    sc = F.score(base + rows, S, F.M)
    print("synthetic, all series: drift MASE %.3f, rel. GM %.3f, coverage %.3f" % (sc["drift"]["mase"], sc["drift"]["rel_gm"], sc["drift"]["cov"]))
    for fam in "STW":
        sub = {k: v for k, v in S.items() if k.startswith(fam)}
        s2 = F.score([r for r in base + rows if r["series"].startswith(fam)], sub, F.M)
        print(f"  family {fam}: drift {s2['drift']['mase']:.3f}, naive {s2['naive']['mase']:.3f}, best {min(s2, key=lambda m: s2[m]['mase'])} {min(v['mase'] for v in s2.values()):.3f}")
    y, _ = F.ims_series()
    I = {"b1": y}
    r2 = F.rolling(I, {"drift": F.f_drift, "drift36": lambda y, h: F.f_drift_w(y, h, 36)}, F.IMS_ORIGINS, F.IMS_H)
    F.add_intervals(r2, I, F.IMS_NCAL)
    ib = F.read_csv(F.HERE / "expected" / "baselines_ims.csv")
    k, _ = F.onset(y)
    for lab, sel in (("all", lambda o: True), ("before onset", lambda o: o < k), ("from onset", lambda o: o >= k)):
        s3 = F.score([r for r in ib + r2 if sel(r["origin"])], I, 1)
        print(f"IMS {lab}: drift MASE {s3['drift']['mase']:.3f}, drift36 {s3['drift36']['mase']:.3f} (cover {s3['drift36']['cov']:.3f}), naive {s3['naive']['mase']:.3f}")


if __name__ == "__main__":
    main()
