import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        # Step 1: Average the last axis and retain it for broadcasting; [B,L,1].
        mean = x.mean(axis=-1, keepdims=True)

        # Step 2: Subtract the mean from each feature; [B,L,D].
        centered = x - mean

        # Step 3: Average squared deviations to obtain the variance; [B,L,1].
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # Step 4: Divide by sqrt(variance + 1e-5) to avoid division by zero.
        normalized = centered / np.sqrt(variance + 1e-5)

        # Step 5: Apply the learned scale and bias by broadcasting; [B,L,D].
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
        # Step 1: Separate head and feature axes; [B,L,D] -> [B,L,H,64]. [TODO-02]
        # 每份特征分给多个头，每个头拿到 64 个数。
        heads = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)

        # Step 2: Move the head axis before tokens; [B,L,H,64] -> [B,H,L,64]. [TODO-02]
        # 把头放在位置前面，方便每个头单独算分。
        return heads.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        # Step 1: Apply the combined linear projection; [B,L,D] -> [B,L,3D]. [TODO-03]
        # Original OpenCLIP linear weights are [out,in], so use weight.T.
        # 一次算出三组数，权重转置后才能对上输入的长度。
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # Step 2: Slice the last axis into three D-feature arrays Q, K and V. [TODO-03]
        # 把结果分成用于比较的 Q、K，以及要取用的 V。
        q, k, v = np.split(qkv, 3, axis=-1)

        # Step 3: Split each array into H heads; [B,L,D] -> [B,H,L,64]. (provided)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: Transpose K's last two axes; [B,H,L,64] -> [B,H,64,L]. [TODO-03]
        # 把 K 的最后两维对调，让每个位置都能和其他位置比较。
        k_transposed = k.swapaxes(-1, -2)

        # Step 5: Multiply Q by K-transposed and divide by sqrt(64); [B,H,L,L]. [TODO-03]
        # 除以每个头宽度的平方根，免得分数太大。
        scores = (q @ k_transposed) / math.sqrt(self.head_dim)

        # Step 6: This OpenCLIP checkpoint has no text padding-key mask. (provided)
        # Causal attention prevents future PAD tokens from affecting the EOT token.

        # Step 7: For causal text attention, hide keys after each query position. (provided)
        # A query at position i can only see keys 0 through i.
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: Subtract each row's maximum before exponentiating; [B,H,L,1]. [TODO-03]
        # 每行先减掉最大的分数，防止后面取指数时溢出。
        shifted = scores - scores.max(axis=-1, keepdims=True)

        # Step 9: Exponentiate the shifted scores; [B,H,L,L]. [TODO-03]
        # 把分数变成非负数，分数越高对应的值越大。
        exp_scores = np.exp(shifted)

        # Step 10: Divide by each row's sum to obtain attention probabilities. [TODO-03]
        # 每行除以自己的总和，得到加起来等于 1 的权重。
        probabilities = exp_scores / exp_scores.sum(axis=-1, keepdims=True)

        # Step 11: Weight the values by these probabilities; [B,H,L,64]. [TODO-03]
        # 用算好的权重把各个位置的 V 加在一起。
        weighted = probabilities @ v

        # Step 12: Move tokens before heads; [B,H,L,64] -> [B,L,H,64]. [TODO-03]
        # 把位置移回头的前面，准备把各头拼回去。
        weighted = weighted.transpose(0, 2, 1, 3)

        # Step 13: Join H heads back into D features; [B,L,H,64] -> [B,L,D]. [TODO-03]
        # 把同一个位置的所有头接成一条向量。
        combined = weighted.reshape(x.shape[0], x.shape[1], self.width)

        # Step 14: Apply the output linear projection; [B,L,D]. [TODO-03]
        # 再乘一次权重，把各个头的信息合在一起。
        return combined @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        # Step 1: Flatten the array to visit scalar values with a plain Python loop.
        values = x.reshape(-1)
        activated = []

        # Step 2: Evaluate erf(x/sqrt(2)); math.erf is a Python standard-library function.
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # Step 3: Restore the original shape and float32 dtype.
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # Step 4: Apply GELU(x)=0.5*x*(1+erf(x/sqrt(2))), matching the actual weights.
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        # Step 1: Normalize features before attention; [B,L,D]. [TODO-04]
        # 先把每个位置的数值调整到合适的范围。
        normalized = self.norm1(x)

        # Step 2: Run attention with the supplied causal settings. [TODO-04]
        # 文本要挡住后面的位置，图片可以看所有位置。
        attended = self.attention(normalized, causal=causal)

        # Step 3: Add the attention output to the original input (first residual). [TODO-04]
        # 把注意力的结果加回原来的输入。
        x = x + attended

        # Step 4: Normalize again before the MLP; [B,L,D]. [TODO-04]
        # 进入后面的两层计算前，再调整一次数值。
        hidden = self.norm2(x)

        # Step 5: Apply the first linear layer; [B,L,D] -> [B,L,4D]. [TODO-04]
        # 先把每个位置的特征宽度扩大到原来的四倍。
        hidden = hidden @ self.fc1_weight.T + self.fc1_bias

        # Step 6: Apply GELU to the 4D hidden features. [TODO-04]
        # 用老师给的 GELU，让这层不只是一次乘加。
        hidden = self.gelu(hidden)

        # Step 7: Apply the second linear layer; [B,L,4D] -> [B,L,D]. [TODO-04]
        # 把特征宽度缩回原来的大小。
        hidden = hidden @ self.fc2_weight.T + self.fc2_bias

        # Step 8: Add the MLP output to x (second residual); [B,L,D]. [TODO-04]
        # 把这一段处理后的结果也加回它的输入。
        return x + hidden

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    def patchify(self, images):
        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072]."""
        # Step 1: Separate patch-grid axes from pixels; [B,3,7,32,7,32]. [TODO-01]
        # 把高度和宽度各拆成块的位置和块里的像素。
        grid = images.reshape(images.shape[0], 3, 7, 32, 7, 32)

        # Step 2: Put patch rows/columns before patch pixels; [B,7,7,3,32,32]. [TODO-01]
        # 把块的行列放前面，这样同一块的像素就排在一起。
        patches = grid.transpose(0, 2, 4, 1, 3, 5)

        # Step 3: Flatten in row-major patch order; 49 patches, 3*32*32=3072 pixels. [TODO-01]
        # 按从左到右、从上到下的顺序排好 49 个小块。
        return patches.reshape(images.shape[0], 49, 3072)

    def embed(self, images):
        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
        # Step 1: Turn the pixels into forty-nine patch vectors; [B,49,3072]. (provided)
        patches = self.patchify(images)

        # Step 2: Project each patch to 768 features; [B,49,768]. [TODO-05]
        # The original patch convolution has no bias and uses [out,in] weights.
        # 把每个小块的 3072 个像素数转成 768 个特征。
        patch_tokens = patches @ self.patch_weight.T

        # Step 3: Repeat the CLS token for every image; [1,1,768] -> [B,1,768]. (provided)
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: Prepend CLS to the patch sequence; [B,50,768]. [TODO-05]
        # 在 49 个小块前放一个用来汇总全图的位置。
        tokens = np.concatenate((cls, patch_tokens), axis=1)

        # Step 5: Add the learned position vectors by broadcasting; [B,50,768]. [TODO-05]
        # 给每个位置加上对应的位置向量。
        return tokens + self.position

    def __call__(self, images):
        """TODO-06: Return unit-length image vectors; [B,512]."""
        # Step 1: Build patch/CLS embeddings; [B,50,768]. (provided)
        x = self.embed(images)

        # Step 2: Normalize the visual tokens before the Transformer. [TODO-06]
        # 进第一层之前，先把图像序列的数值调整一下。
        x = self.pre_norm(x)

        # Step 3: Run all 12 Transformer layers with all image tokens visible. [TODO-06]
        # 依次跑完 12 层，图像的各个位置可以互相看。
        for block in self.blocks:
            x = block(x, causal=False)

        # Step 4: Select CLS at token zero; [B,50,768] -> [B,768]. [TODO-06]
        # 取出第 0 个位置，它是整张图的汇总。
        cls = x[:, 0, :]

        # Step 5: Normalize CLS, then project into the shared space; [B,512]. [TODO-06]
        # visual.proj is already [in,out], so do NOT transpose it.
        # 把汇总结果从 768 个数变成图文共用的 512 个数。
        output = self.post_norm(cls) @ self.projection

        # Step 6: Sum squared features, then take sqrt for row lengths; [B,1]. [TODO-06]
        # 平方后相加再开根号，算出每行向量的长度。
        lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))

        # Step 7: Clamp lengths below 1e-12 with boolean indexing. [TODO-06]
        # 给太短的长度一个下限，免得后面除以零。
        lengths[lengths < 1e-12] = 1e-12

        # Step 8: Divide each vector by its length using broadcasting; [B,512]. [TODO-06]
        # 每行除以自己的长度，后面可以直接用点积比较。
        return output / lengths

