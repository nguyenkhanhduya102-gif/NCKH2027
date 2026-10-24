Ket qua xuat tu ANSYS Fluent 2D — ca verification twin 1D (docs/HUONG_DAN_FLUENT_2D.md).

BON RUN, moi run mot thu muc con (muc 4.9 cua huong dan):
  main/    dt 0,25 s, A_mush 1e6, rho 1000   — so lieu chinh
  dt05/    dt 0,5  s                          — time-step independence
  mush5/   A_mush 1e5                         — thuan dan nhiet
  rho917/  rho 917                            — kiem du doan +4,3 %
  grid200/ luoi 200 x 8 (dt 0,25, 1e6, 1000)  — hoi tu luoi

Trong MOI thu muc run:
  ansys2d_t<t>.csv       t = 25, 50, 75, 100, 150, 200, 300, 400, 600, 900, 1200, 1800
                         ASCII, delimiter phay, Location = Node, GIU HEADER cua Fluent,
                         4 dai luong: X-Coordinate, Y-Coordinate, Static Temperature, Liquid Fraction
                         (xuat TOAN BO node; script tu gop theo y)
  wall_hx_heat_rate.out  Flux Report "Total Heat Transfer Rate" tai wall_hx, ghi MOI buoc

Doi chieu:
  python -m src.validation.compare_ansys --run main
  python -m src.validation.compare_ansys --all
Ket qua: results/validation_fluent/<run>/compare.json, cross_runs.json

Thu script truoc khi co du lieu (bo gia-Fluent sinh tu twin, phai ra 0,00 %):
  python -m src.validation.export_ansys_scenario --pseudo-fluent results/validation_fluent/_pseudo/main
  python -m src.validation.compare_ansys --dir results/validation_fluent/_pseudo/main
