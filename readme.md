一、研究背景与问题

近年来，以 LLaVA 为代表的视觉语言大模型在图像问答、图像描述和多模态推理任务中取得了较好效果。其基本流程是先由视觉编码器提取图像 patch 特征，再通过投影层将视觉特征映射到语言模型隐空间，最后与文本 token 一起输入大语言模型进行生成。该框架虽然具备较强的开放式理解能力，但在实际应用中仍然容易出现多模态幻觉问题，例如模型回答图像中不存在的物体、错误描述物体属性，或把无关区域与问题中的对象建立联系。

多模态幻觉的一个重要原因是：图像 patch token 与文本 token 在 Transformer 注意力中被统一处理，但注意力连接本身缺少结构性约束。原始注意力主要依赖内容相似度学习 token 之间的关联，当训练数据不足、视觉特征不明确或问题带有诱导性时，模型可能把注意力分配到错误对象、属性或关系上，进而产生错误回答。

本课题拟在 LLaVA 注意力机制中引入 TLC-Attention。这里的 TLC 分别来自类型论、范畴论和线性逻辑的设计直觉，但本研究不构造严格形式化逻辑系统，而是将其转化为可微、可训练、可消融的注意力先验，用较小的工程改动增强多模态模型对对象、属性和关系的约束能力，从而降低视觉幻觉。

二、研究目标

本课题目标是在不大幅修改 LLaVA 主干结构的前提下，设计并验证一种轻量级注意力增强方法，使模型在图像问答任务中具备更合理的图文 token 连接偏好。具体目标包括：

1. 在 LLaMA 自注意力中加入类型兼容偏置，引导对象、属性、关系等潜在类型之间形成更合理的注意力连接。
2. 利用注意力图中的二跳关系构造组合偏置，增强模型对对象-关系-对象、对象-属性等组合结构的建模能力。
3. 对对象相关注意力质量进行软校准，缓解模型对视觉对象的过度复制或忽略。
4. 基于 POPE 等幻觉评测数据集，对 TLC-Attention 与原始 LLaVA 进行对比和消融实验。

三、研究内容与方法

3.1 总体思路

本研究以 LLaVA-v1.5-7B 为基础模型，在语言模型的 LLaMA Attention 前向过程中加入 TLC 先验。该方法不改变视觉编码器、投影层、FFN、残差连接和归一化结构，只在注意力计算中增加少量可学习参数和可控强度的 soft bias。

标准注意力 logits 为：
基础 logits（每个 head）
$$S_{\mathrm{base}} = \frac{QK^\top}{\sqrt{d}}$$
TLC-Attention 在此基础上加入类型兼容偏置和关系组合偏置，并在 softmax 后进行对象资源软校准。整体形式为：
S = S_base + alpha * B_type + beta * B_comp
A = softmax(S)
A' = ResourceCalibration(A)
其中 `alpha`、`beta`、`gamma` 分别控制三类 TLC 先验的强度。

3.2 类型兼容偏置

由于 LLaVA 中图像 token 不是由词嵌入表产生，而是由视觉特征经过 `mm_projector` 后拼接到 `inputs_embeds`，因此不能依赖 token id 或词表行来判断类型。本研究从每层 hidden state 中学习一个 latent type 分布：
类型分布（对 query 与 key 位置）
$$p_i = \mathrm{softmax}(W h_i / \tau),\quad p^{\mathrm{key}}_j \ \text{与}\ p_i\ \text{同法；若 key 来自无 hidden 的 cache 段则取均匀分布。}$$

默认设置 4 类潜在类型，可理解为对象、属性、关系和动作。它们不是人工标注的硬标签，而是模型内部学习出的软类型分布。随后通过兼容矩阵 `C` 计算 query token 与 key token 之间的期望兼容度：
期望兼容度（与代码 $$p_q^T C p_k$$ 一致）
$$B_{\mathrm{type},ij} = \sum_{a,b} p_i(a) C_{ab} p^{\mathrm{key}}_j(b)$$

该偏置被加到 attention logits 上，用于鼓励更合理的 token 连接。与 hard mask 不同，该方法不会强行切断跨类型信息流，因此仍保留 object-attribute、object-relation 等必要组合能力。
$$S \leftarrow S_{\mathrm{base}} + \texttt{attentionmask} + \alpha \cdot B_{\mathrm{type}}$$

3.3 关系组合偏置

多模态理解不仅需要识别单个对象，还需要理解对象之间的关系。受范畴论中“关系可组合”思想启发，本研究利用当前注意力图构造二跳关系先验。先由基础 logits 得到一跳关系分布：
$$P = \mathrm{softmax}(S_{\mathrm{base}})\quad\text{（按最后一维，即 key 维）}$$

再通过矩阵乘法得到二跳可达性：
$$P^{(2)} = P \cdot P$$

若 token i 能较强关注 token k，且 token k 能较强关注 token j，则 i 到 j 的二跳关系也应被适度鼓励。因此构造组合偏置：
$$B_{\mathrm{comp}} = \log(\epsilon + P^{(2)}),\quad \epsilon=\texttt{tlccompeps}\ (\text{默认 }10^{-6})$$

并以 `beta` 为权重加回 attention logits。该方法不依赖外部对象图或检测框，只利用模型内部注意力关系，适合当前 LLaVA 架构的最小侵入式改造。
$$S \leftarrow S + \beta \cdot B_{\mathrm{comp}},\quad \beta=\texttt{tlccompbeta}\ (\text{默认 }0.6)$$

3.4 对象资源软校准

多模态幻觉中常见的一类错误是模型把不存在的对象说成存在，或忽略图像中真实存在的对象。受线性逻辑中“资源不应被任意复制或丢弃”的思想启发，本研究对对象相关注意力质量进行软校准。

设$$A_{ij} $$为 softmax 后注意力，$$ p^{\mathrm{obj}}_j$$ 为 key token 的对象概率，则每个 query 的对象注意力质量为：
（对象键概率（key 侧）：$$p^{\mathrm{obj}}_j = p^{\mathrm{key}}_j[\texttt{tlcobjtypeindex}]$$（默认索引 0））
$$m_i = \sum_j A_{ij} p^{\mathrm{obj}}_j$$

以当前序列 key 侧平均对象概率作为目标对象质量：
$$\hat{m} = \frac{1}{K}\sum_j p^{\mathrm{obj}}_j$$

通过指数缩放调整对象 key 的注意力权重：
$$s_i = \exp\bigl(\gamma \cdot (\hat{m} - m_i)\bigr),\quad \gamma=\texttt{tlcresgamma}\ (\text{默认 }0.4)$$
仅对对象键放大/缩小并重归一化：
$$\tilde{A}_{ij} = A_{ij}\cdot\bigl(1 + (s_i - 1)\cdot p^{\mathrm{obj}}_j\bigr),\quad A'_{ij} = \frac{\tilde{A}_{ij}}{\sum_{j'}\tilde{A}_{ij'} + \texttt{tlcreseps}}$$

若当前 query 对对象关注不足，则适度上调对象 key；若对象关注过强，则适度下调。最后重新归一化，保证注意力仍为合法概率分布。该过程全程可微，不使用 `argmax` 或 one-hot 硬约束，因此训练稳定性更好。

四、实现方案
当前实现基于 LLaVA 代码库，主要改动如下：

1. 在 `llava/train/llama_tlc_attn_monkey_patch.py` 中重写 LLaMA Attention forward，加入 TLC 类型偏置、组合偏置和资源软校准。
2. 在 `llava/train/train_tlc.py` 中增加 TLC 训练入口，支持 `tlc_alpha`、`tlc_comp_beta`、`tlc_res_gamma` 等参数配置。
3. 在训练流程中提前注册 `tlc_type_proj` 和 `tlc_compat`，确保 TLC 参数能被优化器训练。
4. 在 checkpoint 中保存 `tlc_trainables.bin`，并在模型加载时根据 config 自动恢复 TLC 参数。
5. 在评测入口中支持启用 TLC 注意力路径，用于和 baseline 进行一致化对比。

该方案保持 LLaVA 主体结构不变，主要增加少量注意力层参数，因此适合在单卡有限显存环境下通过 LoRA 和 4bit 量化进行实验。

五、实验设计
5.1 数据集与任务
实验拟采用 POPE 作为主要幻觉评测数据集。POPE 通过 yes/no 问答形式评估模型是否会将不存在的对象判断为存在，适合检测多模态大模型中的对象幻觉问题。实验包含 random、popular、adversarial 三类问题设置，以观察模型在不同诱导强度下的鲁棒性。

5.2 对比方法
实验设置如下：
1. Baseline：原始 LLaVA-v1.5-7B。
2. TLC full：启用类型兼容偏置、关系组合偏置和对象资源软校准。
3. Type only：仅启用 `alpha`，关闭 `beta` 和 `gamma`。
4. Type + Composition：启用 `alpha` 和 `beta`，关闭 `gamma`。
5. TLC zeros init：兼容矩阵使用零初始化，验证结构本身与先验初始化的影响。

5.3 评价指标
主要指标包括 Accuracy、Precision、Recall、F1 score 和 Yes ratio。其中 Precision 和 Yes ratio 对幻觉问题尤其重要：若模型倾向于过多回答 yes，则可能说明其存在较强对象幻觉。

5.4 初步进展
当前代码已完成 TLC 注意力原型、训练入口、参数保存与加载路径的基本闭环，并已在 POPE 小规模评测流程上完成 baseline 与 TLC 的输出对比。已有初步结果显示，当前配置下 TLC 与 baseline 的 yes/no 归一化指标基本一致，但 raw answer 存在一定差异。这说明 TLC 路径已经能够影响生成文本，但仍需要进一步通过训练、超参消融和 cache 行为对比验证其对幻觉指标的实际改善。

六、创新点
1. 提出一种面向多模态幻觉抑制的 TLC-Attention，将类型兼容、关系组合和对象资源校准统一到注意力机制中。
2. 方法不依赖外部目标检测器、人工类型标注或硬规则掩码，而是基于 hidden state 和注意力图构造可微 soft prior。
3. 在不修改 LLaVA 主干结构的情况下实现注意力增强，具备较好的工程可落地性和可消融性。
4. 将对象幻觉问题从“生成结果错误”进一步关联到“图文 token 注意力连接不合理”，为多模态幻觉抑制提供新的分析角度。

七、研究计划
第一阶段：完善 TLC 参数训练、保存、加载和评测链路，确保实验可复现。
第二阶段：在 POPE 上完成 baseline、TLC full 和各类消融实验，重点分析 Precision、F1 和 Yes ratio 变化。
第三阶段：调整 `alpha`、`beta`、`gamma` 等超参数，评估三类先验对幻觉抑制的独立贡献。
第四阶段：分析典型样例，观察 TLC 对对象存在性判断、属性描述和关系描述的影响，并总结方法局限。

八、预期成果
本课题预期形成一种轻量级 TLC-Attention 方法，并在 LLaVA 上完成可运行实现。通过 POPE 等幻觉评测，验证该方法是否能减少对象误判和过度 yes 倾向。同时，通过消融实验分析类型兼容偏置、关系组合偏置和对象资源软校准三部分的作用，为后续多模态大模型幻觉抑制研究提供可复用的注意力约束方案。

