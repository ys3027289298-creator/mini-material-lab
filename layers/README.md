# layers

`make test` 跑自检。

层混合（`layer_weight` / `layer_weight_smooth` / `layer_height_corrected`）之外，
含清漆层：

- `coat_highlight` — 清漆自身高光：`D(n.h, rough) * F(v.h, f0) / (4 n.v n.l)`。
- `coat_absorption` — 按清漆吸收压暗下层：`exp(-sigma_a * thickness)`。
- `clearcoat_look` — 由厚度定压暗、由粗糙度定高光峰值，返回两者。
- `coat_blur_normal` — 清漆自身粗糙度对下层法线的卷积（向几何法线压平的宽度）。
