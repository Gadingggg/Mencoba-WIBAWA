from sympy import symbols, Matrix, nonlinsolve, zeros, im, N
import numpy as np

# Definisi variabel
x, y, z, L1, L2 = symbols('x y z L1 L2')

variabel_ori= Matrix([x, y, z])
variabel_plus = Matrix([x, y, z, L1, L2])

# Fungsi tujuan
fungsi_tujuan = Matrix([2*x**2 + y**2 + 3*z**2])

# Kendala
kendala1 = Matrix([x*y + z**2 - 10])
kendala2 = Matrix([x**2 + y*z - 8])

# Fungsi Lagrange
Lagrange = Matrix([2*x**2 + y**2 + 3*z**2 + L1*(x*y + z**2 - 10) + L2*(x**2 + y*z - 8)])

# Gradien Lagrange
turunan1_L = Lagrange.jacobian(variabel_plus)

print(f"Gradien Lagrange = {turunan1_L}")

# Mencari semua akar, termasuk kompleks
akar_all = nonlinsolve(turunan1_L, (x, y, z, L1, L2))

print(f"Total akar termasuk akar imajiner kompleks = {len(akar_all)}")

# Mengambil akar real saja
akar_R = [sol for sol in akar_all if all(im(v) == 0 for v in sol)]

print(f"Total akar real = {len(akar_R)}")

# Mengubah akar real ke bentuk dictionary
akar = [dict(zip((x, y, z, L1, L2), [round(float(N(v)), 4) for v in sol])) for sol in akar_R]

print(f"Akar-akar Real Desimal = {akar}")
print()

# Bordered Hessian
nol = zeros(2, 2)

jakob = (kendala1.col_join(kendala2)).jacobian(variabel_ori)

hess = turunan1_L[:, :3].jacobian(variabel_ori)

bordered_H = nol.row_join(jakob).col_join(jakob.T.row_join(hess))

print(f"Bordered Hessian Simbolik = {bordered_H}")
print()

# Uji setiap titik kritis
for n in range(len(akar)):
    print(f"Titik kritis ke-{n} yang diuji = {akar[n]}")

    Bor_H_num = np.array(bordered_H.subs(akar[n]).tolist(),dtype=float)

    # Determinan bordered Hessian 5x5
    D5 = np.linalg.det(Bor_H_num)

    # Nilai fungsi tujuan
    nilai_fungsi = fungsi_tujuan[0].subs(akar[n])

    # Status titik kritis
    if D5 > 0:
        status = "Minimum"
    elif D5 < 0:
        status = "Maksimum"
    else:
        status = "Tidak dapat ditentukan"

    print(f"D5 = {D5}")
    print(f"Nilai f = {nilai_fungsi}")
    print(f"Status = {status}")
    print()