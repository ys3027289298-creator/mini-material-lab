# alpha

预乘透明度混合、暗边深度、预乘后量化误差。`make test` 跑自检。

- 混合：`mix_straight`（源乘 alpha）与 `mix_premult`（源已乘 alpha，不再乘）。
  `mix_double_multiply` 是预乘贴图套普通公式的错误，用于测量暗边。
- 暗边：`rim_depth(a) = a(1-a)`；峰值 0.25（a=0.5）。
  全程均值：线性过渡 `1/6`，平滑过渡 `9/70`。
- 量化：`premul_color_error_linear8` = `(0.5/255)/a`；
  `premul_color_error_srgb8` 按 sRGB 码格实测。
- 压缩：`recommend_format` 只接受 8-bit alpha + 线性空间（BC7_linear / ASTC4x4_linear / RGBA16F）。
