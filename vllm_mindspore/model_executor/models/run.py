def prepare_inputs(input_ids, is_prefill):
    '''
    :return: input_ids, batch_valid_len, slot_mapping, attention_mask, key_cache
    '''


class LowerTriangularMaskWithDynamic(nn.Cell):

    def __init__(self, seq_length):
        self.lower_triangle_mask = Tensor(
            np.triu(np.ones(shape=(128, 128), dtype=np.float16), 1) * mask_coeff, dtype=compute_type
        )
        self.upper_triangle_mask = Tensor((1 - np.tril(np.ones(shape=(seq_length, seq_length)))).astype(np.bool_),
                                          mstype.bool_)
        self.gather = P.Gather()

    def construct(self, tokens=None, masks=None, seq_chunk=None):
        """Forward process of the CausalMask"""
        if not self.use_pfa:
            return super().construct(tokens, masks, seq_chunk)
        seq_len = self.shape(tokens)[1]
        lower_triangle_mask = self.lower_triangle_mask
        if self.is_dynamic:
            lower_triangle_mask = self.slice(self.lower_triangle_mask, (0, 0), (seq_len, seq_len), (1, 1))
        attention_mask = self.expand_dim(lower_triangle_mask, 0)
        attention_mask = self.sub(self.one, attention_mask)
        attention_mask = self.expand_dim_post(attention_mask, 1)
        attention_mask = self.cast(attention_mask, mstype.bool_)
        return attention_mask

    def get_ifa_mask(self, batch_valid_length):
        mask = self.gather(self.upper_triangle_mask, batch_valid_length, 0)
        mask = self.expand_dim_post(mask, 1)
        mask = self.expand_dim_post(mask, 1)
        return mask

def generate(input_ids):
    kv_caches = []
    for i in range(config.layers):
        kv_caches[layer_name] = torch.zeros(kv_cache_shape, dtype=dtype, device=self.device)
    is_finished = False
    seq_len = input_ids.shape[1]
    model_inputs['input_ids'] = input_ids
    model_inputs['batch_valid_len'] = ms.Tensor([seq_len], mstype.int32)
    model_inputs['key_cache'] = kv_caches  #[bs, max_model_len, hidden_size)
    is_prefill = True
    while not is_finished:
        model_inputs['attention_mask'] = self.causal_mask(input_ids) if is_prefill else \
            self.causal_mask.get_ifa_mask(model_inputs['batch_valid_len'])
        hidden_states = model(model_inputs)[0, -1, :]
        # lmhead
        logits = model.lm_head(hidden_states)
        # postprocess
        token_id = ops.argmax(logits)

        is_finished == token_id in generation_config.eos_token_id or \
          batch_valid_len + 1 == generation_config.max_len

        model_inputs['input_ids'] = token_id
        model_inputs['batch_valid_len'] = batch_valid_len + 1
        model_inputs['slot_mapping'] = ms.Tensor(np.arange(model_inputs['batch_valid_len'].numpy()))

