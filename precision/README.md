# precision

`make test` 跑自检。

按平台存储精度给材质参数分组。移动端 10-bit UNORM，桌面 16-bit UNORM；
参数的量化步长（范围宽度 / 级数）超过色带阈值即归桌面组。

- 阈值 `TAU = 1/1024`（10-bit 的 LSB，色带起点）
- 分界宽度 `W* = TAU·2^10 = 1.0`，反解位深 `b* = log2(W*/TAU) = 10`
- 桌面覆盖到 `TAU·2^16 = 64.0`

规则：

```
group(W, b) = shared     if W / 2^b <= TAU
            = desktop16  otherwise
```

结果：共享组 19 个，桌面组 18 个，差 5.3%。
