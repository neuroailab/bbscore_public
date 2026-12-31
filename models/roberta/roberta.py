import numpy as np
import torch
import torch.nn as nn

from transformers import AutoModel, AutoTokenizer

# RoBERTa-large (FacebookAI) bidirectional masked-LM encoder. It is the only
# text model here that is bidirectional rather than a causal decoder, so every
# token attends to the whole sequence and the model MUST receive an
# attention_mask or right-padding contaminates every position.
#
# The shared FeatureExtractor calls ``model(x)`` with a single positional arg
# (no kwargs unpacking) and applies the model's preprocess_fn when the dataset
# is built. So preprocess_fn returns a bare right-padded input_ids tensor (the
# proven contract used by gpt2 / mamba / llama3) and the attention_mask is
# derived INSIDE a thin module wrapper (_RobertaWithMask) from the pad-token id.
#
# postprocess_fn keeps the FULL token representation: no averaging, no
# last-token selection. The entire (B, T, D) block is returned and the
# downstream kernel_ridge handles the sequence axis.
#
# Because the encoder is wrapped, the block prefix is
# ``roberta.encoder.layer.{N}`` (RobertaModel is stored as the ``roberta``
# submodule; 24 layers, hidden 1024). Pass layer names WITHOUT any
# ``_orig_mod.`` prefix -- the FeatureExtractor resolves it.
_ROBERTA_LARGE = "FacebookAI/roberta-large"


class _RobertaWithMask(nn.Module):
    """Wraps a RoBERTa encoder so ``forward(input_ids)`` builds its own
    attention_mask from the pad-token id.

    Needed because the FeatureExtractor forwards a single positional tensor and
    never supplies a mask; without it a bidirectional encoder would attend to
    the padding.
    """

    def __init__(self, roberta: nn.Module, pad_token_id: int):
        super().__init__()
        self.roberta = roberta
        self.pad_token_id = int(pad_token_id)

    def forward(self, input_ids):
        attention_mask = (input_ids != self.pad_token_id).long()
        return self.roberta(input_ids=input_ids,
                            attention_mask=attention_mask)


class RoBERTa:
    """Loads pre-trained RoBERTa bidirectional-encoder variants."""

    def __init__(self):
        """Initializes the loader."""
        self.model_mappings = {
            "RoBERTa-Large": (_ROBERTA_LARGE),
        }

        self.tokenizer = AutoTokenizer.from_pretrained(_ROBERTA_LARGE)
        # RoBERTa ships a dedicated <pad> token. Pad on the RIGHT so the real
        # tokens occupy the leading positions of the kept full representation.
        self.tokenizer.padding_side = 'right'
        self.context_length = 512  # RoBERTa max token sequence length
        # Current processor
        self.static = False
        self.modality = "text"

    def preprocess_fn(self, input_data):
        """
        Tokenize input text for the bidirectional encoder.

        Args:
            input_data: text + its context (all words before up to context
                length), a list of such strings, or a tensor of token IDs.

        Returns:
            torch.Tensor: Right-padded token IDs (bare tensor, matching the
            causal text wrappers). The matching attention_mask is rebuilt from
            the pad-token id inside ``_RobertaWithMask.forward``.

        Raises:
            ValueError: If the input type is unsupported.
        """

        if torch.is_tensor(input_data):
            return input_data

        if isinstance(input_data, str):
            encoded = self.tokenizer(
                input_data,
                return_tensors='pt',
                padding='max_length',
                truncation=True,
                max_length=self.context_length,
            )
            return encoded['input_ids'].squeeze(0)

        if isinstance(input_data, list):
            if not input_data:
                return torch.empty((0, 0), dtype=torch.long)
            if not all(isinstance(elem, str) for elem in input_data):
                raise ValueError(
                    "All elements must be strings when providing a list of "
                    "inputs.")

            encoded = self.tokenizer(
                input_data,
                return_tensors='pt',
                padding='max_length',
                truncation=True,
                max_length=self.context_length,
            )
            return encoded['input_ids']

        raise ValueError(
            "Input should be a string, list of strings, or tensor of token "
            "IDs.")

    def get_model(self, identifier):
        """
        Loads a RoBERTa model based on the identifier.

        Args:
            identifier (str): Identifier for the RoBERTa variant.

        Returns:
            model: The loaded RoBERTa model, wrapped so it builds its own
                attention_mask from the pad-token id.

        Raises:
            ValueError: If the identifier is unknown.
        """
        for prefix, model_params in self.model_mappings.items():
            if identifier == prefix:
                roberta = AutoModel.from_pretrained(model_params)
                pad_id = self.tokenizer.pad_token_id
                if pad_id is None:
                    pad_id = getattr(roberta.config, 'pad_token_id', 1) or 1
                # Store on self (mirrors gpt2/olmo2): get_model_instance()
                # calls get_model() but discards the return value, so the
                # wrapper must persist the model on self.model.
                self.model = _RobertaWithMask(roberta, pad_id)
                return self.model
        return None

    def postprocess_fn(self, features):
        """Return the FULL token representation -- no averaging, no pooling.

        RoBERTa is bidirectional, so every position already encodes the whole
        sequence; the entire (B, T, D) block is kept and passed downstream.
        """
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features)

        # Collapse an extracted singleton layer axis (B, 1, T, D) -> (B, T, D)
        # if present; otherwise return the captured representation untouched.
        if features.dim() == 4 and features.size(1) == 1:
            features = features[:, 0]

        return features
