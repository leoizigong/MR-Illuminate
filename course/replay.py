"""单张、冻结 UNet 的精确注入。每次处理结束后清除本张缓存。"""
from contextlib import contextmanager


def eligible(module, x, encoder, mask):
    """全覆盖仅对无额外残差的单张自注意力成立，保守拒绝其他情形。"""
    return (module.place_in_unet == "up" and module.attn_name_value == "attn1"
            and not module.training and not module.residual_connection
            and encoder is None and mask is None and x.ndim == 3 and x.shape[0] == 1)


def key(module):
    return (module.place_in_unet, module.attn_name_value, module.t, module.res, module.block)


@contextmanager
def replay(model, mode):
    """在模型注册钩子时切换实现。仅用于单进程串行实验。"""
    import main_utils as hooks
    original_capture = hooks.attention_feature_capture
    original_inject = hooks.attention_feature_injection
    stats = dict(hits=0, stored=0, fallbacks=0)
    projected = {}

    def capture(self, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        result = original_capture(self, hidden_states, encoder_hidden_states, attention_mask, **kwargs)
        if eligible(self, hidden_states, encoder_hidden_states, attention_mask):
            k = key(self)
            # 投影后输出若和下游输入同形，可直接保存。移除原始投影前副本以免占用两份显存。
            if mode == "projected" and result.shape == hidden_states.shape:
                projected[k] = result.detach()
                del model.attention_feature_buffer[k]
            stats["stored"] += 1
        return result

    def inject(self, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        k = key(self)
        if eligible(self, hidden_states, encoder_hidden_states, attention_mask):
            if k in projected:
                result = projected.pop(k)
                if result.shape != hidden_states.shape or result.device != hidden_states.device:
                    raise ValueError("反演与采样的形状或设备不匹配")
                stats["hits"] += 1
                return result
            saved = model.attention_feature_buffer.get(k)
            if saved is not None and saved.shape == hidden_states.shape:
                # 消融路径：省去 Q/K/V 和注意力核，保留输出投影与缩放。
                stats["hits"] += 1
                saved = model.attention_feature_buffer.pop(k)
                return self.to_out[1](self.to_out[0](saved)) / self.rescale_output_factor
        if k in projected:
            raise RuntimeError("采样条件已改变，不允许跨条件复用投影")
        if encoder_hidden_states is None:
            stats["fallbacks"] += 1
        return original_inject(self, hidden_states, encoder_hidden_states, attention_mask, **kwargs)

    if mode not in ("base", "pre", "projected"):
        raise ValueError(mode)
    if mode != "base":
        hooks.attention_feature_capture = capture
        hooks.attention_feature_injection = inject
    try:
        yield stats
        if projected:
            raise RuntimeError("存在未消费的投影缓存")
    finally:
        projected.clear()
        hooks.attention_feature_capture = original_capture
        hooks.attention_feature_injection = original_inject
        model.attention_feature_buffer.clear()
