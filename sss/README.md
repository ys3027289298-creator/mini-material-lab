# sss

次表面散射的扩散距离、散射颜色与各向异性扩散核。`make test` 跑自检。

## 扩散距离

约化散射系数 `sigma_s' = sigma_s (1 - g)`，扩散方程给出

    d = 1 / sqrt(3 * sigma_s' * sigma_a)

`d` 是 3D 均方根扩散长度（mm）。表面光斑的 1/e 半径取 `r = d`，
颜色按通道的 `sigma_a[c]` 各自算 `d[c]`，红色吸收弱、扩散远，边缘因此偏红。

## 各向异性

边界全反射把光压回切向，法向扩散比切向短。取

    kappa = d_n / d_t = cos(theta_c) * a
    cos(theta_c) = sqrt(1 - 1/n^2)
    a = sigma_s' / (sigma_s' + sigma_a)

`kappa` 只由折射率、散射系数和吸收决定，是材质常数。由 `d^2 = d_t^2 + d_n^2`：

    d_t = d / sqrt(1 + kappa^2)
    d_n = kappa * d_t

扩散核从圆 `K(t,n) = exp(-r/d)` 改成椭圆
`K(t,n) = exp(-sqrt((t/d_t)^2 + (n/d_n)^2)) / (2*pi*d_t*d_n)`，
长轴沿切向，短轴沿法向。光斑半径 `r = d_t` 变小，阶跃边缘的最大斜率
`S = 1/(pi*d_t)` 变大。

## 自检

`main` 打印三档扩散距离（0.5 / 1.5 / 4.0 mm）的半径、颜色偏移、修正前后
半径差 `dr` 与锐度差 `ds`。数值参考由各向异性核直接积分给出，两个差与
参考的相对误差均断言小于 20%。
