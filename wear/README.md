# wear

做旧划痕：多朝向噪声组、粗糙度/法线响应、使用度掩膜驱动的密度分布。

`make test` 跑自检，末尾 `all_ok=1` 表示通过，并报出：

- 噪声朝向组数 `report_noise_groups`
- 划痕粗糙度增量 `report_roughness_delta`
- 使用度三权重（金属/木头）`report_weights_metal`、`report_weights_wood`，顺序为曲率、朝向、高度
- 把手/边缘/地面/中心的划痕密度比 `report_density_ratio`，实测值 `measured_density_*` 与最大相对误差 `density_max_relative_error`（阈值两成）
