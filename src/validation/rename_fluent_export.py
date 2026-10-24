"""Doi ten file Automatic Export cua Fluent (gan SO BUOC) sang ten theo THOI GIAN ma."""
import os
import re
import glob
import argparse

from .fluent_case import MARKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--dt', type=float, required=True, help='buoc thoi gian cua run (s)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--delete-others', action='store_true', help='xoa file khong thuoc 12 moc')
    args = ap.parse_args()

    marks = set(int(m) for m in MARKS)
    done, skipped = [], []
    for p in sorted(glob.glob(os.path.join(args.run_dir, 'ansys2d_t*'))):
        base = os.path.basename(p)
        if not os.path.isfile(p) or re.fullmatch(r'ansys2d_t\d+\.csv', base):
            continue
        base = base[:-4] if base.lower().endswith('.csv') else base
        nums = re.findall(r'(\d+)', base)
        if not nums:
            skipped.append(base); continue
        step = int(nums[-1])
        t = step * args.dt
        if abs(t - round(t)) > 1e-9 or int(round(t)) not in marks:
            skipped.append(base)
            if args.delete_others and not args.dry_run:
                os.remove(p)
            continue
        new = os.path.join(args.run_dir, f'ansys2d_t{int(round(t))}.csv')
        done.append((base, os.path.basename(new)))
        if not args.dry_run:
            if os.path.exists(new):
                os.remove(new)
            os.rename(p, new)

    for a, b in done:
        print(f"  {a}  ->  {b}")
    print(f"{'[dry-run] ' if args.dry_run else ''}doi ten {len(done)} file; bo qua {len(skipped)} file"
          f"{' (da xoa)' if args.delete_others and not args.dry_run else ''}")
    have = set()
    for p in glob.glob(os.path.join(args.run_dir, 'ansys2d_t*.csv')):
        m = re.fullmatch(r'ansys2d_t(\d+)\.csv', os.path.basename(p))
        if m:
            have.add(int(m.group(1)))
    missing = sorted(marks - have)
    if missing:
        print(f"THIEU moc: {missing}")
    else:
        print("Du 12 moc.")


if __name__ == '__main__':
    main()
