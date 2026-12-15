{
  "cells": [
    {
      "cell_type": "code",
      "execution_count": 1,
      "id": "10b96407",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "10b96407",
        "outputId": "0c55ad79-6e70-4b87-a736-59328bbbfe03"
      },
      "outputs": [
        {
          "name": "stderr",
          "output_type": "stream",
          "text": [
            "[nltk_data] Downloading package punkt_tab to\n",
            "[nltk_data]     C:\\Users\\jan\\AppData\\Roaming\\nltk_data...\n",
            "[nltk_data]   Package punkt_tab is already up-to-date!\n"
          ]
        },
        {
          "data": {
            "text/plain": [
              "True"
            ]
          },
          "execution_count": 1,
          "metadata": {},
          "output_type": "execute_result"
        }
      ],
      "source": [
        "import importlib\n",
        "import subprocess\n",
        "import sys\n",
        "import types\n",
        "import random\n",
        "import json\n",
        "import re\n",
        "import pathlib\n",
        "\n",
        "def import_fix(package: str, pip_name: str = None) -> types.ModuleType:\n",
        "    try:\n",
        "        return importlib.import_module(package)\n",
        "    except ModuleNotFoundError as e:\n",
        "        if e.name != package.split(\".\")[0]:\n",
        "            raise\n",
        "\n",
        "        subprocess.check_call([\n",
        "            sys.executable, \"-m\", \"pip\", \"install\",\n",
        "            pip_name or package\n",
        "        ])\n",
        "\n",
        "        importlib.invalidate_caches()\n",
        "        return importlib.import_module(package)\n",
        "\n",
        "numpy     = import_fix(\"numpy\")\n",
        "plt       = import_fix(\"matplotlib.pyplot\")\n",
        "pywidgets = import_fix(\"ipywidgets\")\n",
        "requests  = import_fix(\"requests\")\n",
        "nltk      = import_fix(\"nltk\")\n",
        "\n",
        "try:\n",
        "    import torch, torchvision\n",
        "except Exception:\n",
        "    # for cuda local, windows compatibile\n",
        "    %pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128\n",
        "finally:\n",
        "    import torch, torchvision\n",
        "\n",
        "import numpy as np\n",
        "\n",
        "from typing import List, Tuple, Dict, Optional\n",
        "from functools import cache\n",
        "from torch.utils.data import DataLoader, Dataset, TensorDataset\n",
        "from matplotlib.figure import Figure\n",
        "from matplotlib.ticker import MaxNLocator\n",
        "from dataclasses import dataclass\n",
        "# %matplotlib inline\n",
        "\n",
        "torch.backends.cudnn.benchmark = True\n",
        "\n",
        "from nltk import word_tokenize\n",
        "nltk.download(\"punkt_tab\")\n"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 2,
      "id": "61e2a15e",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "61e2a15e",
        "outputId": "0ad209d8-777d-41e0-8c10-7b0c0b4f6b38"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "GPU 0: NVIDIA GeForce RTX 2060 (UUID: GPU-ba23c874-bcac-9e5c-3f94-8f3e9fcaf22b)\n"
          ]
        }
      ],
      "source": [
        "!nvidia-smi -L"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 3,
      "id": "dfa87637",
      "metadata": {
        "id": "dfa87637"
      },
      "outputs": [],
      "source": [
        "MY_SEED: int = 1010101\n",
        "\n",
        "torch.manual_seed(MY_SEED)\n",
        "random.seed(MY_SEED)\n",
        "\n",
        "tiny_file: pathlib.Path = pathlib.Path(\"tinyshakespeare.txt\")\n",
        "\n",
        "def get_dataset() -> str:\n",
        "    if tiny_file.exists():\n",
        "        return tiny_file.read_text(\"utf-8\")\n",
        "\n",
        "    tiny_content: str = requests.get(\"https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt\").text\n",
        "    tiny_file.write_text(tiny_content, encoding=\"utf-8\")\n",
        "\n",
        "    return tiny_content\n",
        "\n",
        "\n",
        "data = get_dataset()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 4,
      "id": "ce983a75",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "ce983a75",
        "outputId": "8fa2a991-ed2d-4941-a241-43d05a0d2be0"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "First Citizen:\n",
            "Before we proceed any further, hear me speak.\n",
            "\n",
            "All:\n",
            "Speak, speak.\n",
            "\n",
            "First Citizen:\n",
            "You\n"
          ]
        }
      ],
      "source": [
        "print(data[ : 100])"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 5,
      "id": "6f4b36b0",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "6f4b36b0",
        "outputId": "051df331-6845-4268-f5c4-98f1bb25592b"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "Using cuda device\n"
          ]
        }
      ],
      "source": [
        "from torch import nn\n",
        "GLOBAL_DEVICE: torch.device = torch.device(str(torch.accelerator.current_accelerator().type) if torch.accelerator.is_available() else \"cpu\")\n",
        "GLOBAL_DTYPE: torch.dtype   = torch.float32\n",
        "print(f\"Using {GLOBAL_DEVICE} device\")"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 6,
      "id": "92feae8e",
      "metadata": {
        "id": "92feae8e"
      },
      "outputs": [],
      "source": [
        "# tokenize by word\n",
        "def tokenize_word(text: str) -> List[str]:\n",
        "    pattern: str = r\"\\w+(?:'\\w+)?\"\n",
        "    return re.findall(pattern, text)\n",
        "\n",
        "# tokenize by character\n",
        "def tokenize_char(text: str) -> List[str]:\n",
        "    return [ character for character in text ]"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 7,
      "id": "2af9b69e",
      "metadata": {
        "id": "2af9b69e"
      },
      "outputs": [],
      "source": [
        "class Embedder(nn.Module):\n",
        "    def __init__(self, tokens: List[str], embedding_dimensions: int) -> None:\n",
        "        super().__init__()\n",
        "        self.token_set: Dict[str, int] = {}\n",
        "        self.reversed_token_set: Dict[int, str] = {}\n",
        "        self.__extend_embedding(tokens)\n",
        "        self.embedding_dimensions: int = embedding_dimensions\n",
        "        # weight's can have different dimensions later on;\n",
        "        # currently they're = [0, 1], embedding values can be quite large,\n",
        "        # so in future I can change this to normal distribution\n",
        "        # self.weights: np.ndarray = np.random.rand(len(self.token_set), self.embedding_dimensions)\n",
        "        # self.weights_torch: nn.Parameter = nn.Parameter(\n",
        "        #     torch.rand(len(self.token_set), self.embedding_dimensions, device=GLOBAL_DEVICE, dtype=GLOBAL_DTYPE)\n",
        "        # )\n",
        "\n",
        "        self.weights_torch: nn.Parameter = nn.Parameter(\n",
        "            torch.empty(len(self.token_set), self.embedding_dimensions, device=GLOBAL_DEVICE, dtype=GLOBAL_DTYPE)\n",
        "        )\n",
        "        nn.init.normal(self.weights_torch, mean=0.0, std=self.embedding_dimensions ** (-0.5))\n",
        "\n",
        "    def __extend_embedding(self, tokens: List[str]) -> None:\n",
        "        for token in tokens:\n",
        "            token_id: Optional[int] = self.token_set.get(token, None)\n",
        "            if token_id is None:\n",
        "                new_id: int                     = len(self.token_set)\n",
        "                self.token_set[token]           = new_id\n",
        "                self.reversed_token_set[new_id] = token\n",
        "\n",
        "    def encode(self, tokens: List[str]) -> List[int]:\n",
        "        # this might not be the most performant, but for preprocessing is ok\n",
        "        # the dictionary has to be pre-built :/\n",
        "        # self.extend_embedding(tokens)\n",
        "        return [ self.token_set[token] for token in tokens ]\n",
        "\n",
        "    # this will be a \"forward\" function later on\n",
        "    # def embedd(self, tokens: List[str]) -> np.ndarray:\n",
        "    #     return self.weights[self.encode(tokens)]\n",
        "\n",
        "    def decode(self, vector: List[int]) -> List[str]:\n",
        "        decoded: List[str] = []\n",
        "        try:\n",
        "            decoded = [ self.reversed_token_set[token_id] for token_id in vector ]\n",
        "        except KeyError as ke:\n",
        "            decoded = []\n",
        "\n",
        "        return decoded\n",
        "\n",
        "    def embedd_torch(self, tokens: List[str]) -> torch.Tensor:\n",
        "        return self.weights_torch[self.encode(tokens)]\n",
        "\n",
        "    def total_tokens(self) -> int:\n",
        "        return len(self.token_set)\n",
        "\n",
        "    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:\n",
        "        return self.weights_torch[token_ids]\n",
        "\n",
        "class PositionalEncoder(nn.Module):\n",
        "    def __init__(self, model_dimensions: int, context_window_size: int) -> None:\n",
        "        super().__init__()\n",
        "        self.model_dimensions: int    = model_dimensions\n",
        "        self.context_window_size: int = context_window_size\n",
        "\n",
        "        self.position_table: np.ndarray  = np.zeros((self.context_window_size, self.model_dimensions), dtype=np.double)\n",
        "\n",
        "        for pos in range(self.context_window_size):\n",
        "            for dimension in range(self.model_dimensions):\n",
        "                self.position_table[pos, dimension] = (\n",
        "                    np.sin(pos / (np.power(10000, 2*(dimension // 2) / self.model_dimensions)))\n",
        "                        if dimension % 2 == 0 else\n",
        "                    np.cos(pos / (np.power(10000, 2*(dimension // 2) / self.model_dimensions)))\n",
        "                )\n",
        "\n",
        "        # torch / gpu\n",
        "        self.position_table_torch: torch.Tensor = torch.as_tensor(self.position_table, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "\n",
        "    def get_positional_matrix_np(self) -> np.ndarray:\n",
        "        return self.position_table\n",
        "\n",
        "    def combine_embedding_and_positions_np(self, embeddings: np.ndarray) -> np.ndarray:\n",
        "        # later use embeddings [-2] when batches are introduced\n",
        "        return embeddings * np.sqrt(self.model_dimensions) + self.position_table[ : len(embeddings)]\n",
        "\n",
        "    def get_positional_matrix_torch(self) -> torch.Tensor:\n",
        "        return self.position_table_torch\n",
        "\n",
        "    def combine_embedding_and_positions_torch(self, embeddings: torch.Tensor) -> torch.Tensor:\n",
        "        # assert embeddings.device == GLOBAL_DEVICE\n",
        "        return embeddings * torch.sqrt(torch.as_tensor(self.model_dimensions, device=GLOBAL_DEVICE)) + \\\n",
        "                            self.position_table_torch[ : embeddings.shape[-2]]\n",
        "\n",
        "    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:\n",
        "        return self.combine_embedding_and_positions_torch(embeddings)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 8,
      "id": "a9c59032",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "a9c59032",
        "outputId": "c4c065d2-7b6e-40bd-edf0-bc2ca9bc5450"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "Char tokens: ['F', 'i', 'r', 's', 't', ' ', 'C', 'i', 't', 'i', 'z', 'e', 'n', ':', '\\n', 'B', 'e', 'f', 'o', 'r', 'e', ' ', 'w', 'e', ' ']\n",
            "Word tokens: ['First', 'Citizen', 'Before', 'we']\n",
            "nltk tokens: ['First', 'Citizen', ':', 'Before', 'we']\n",
            "50 Char tokens encoded: [0, 1, 2, 3, 4, 5, 6, 1, 4, 1, 7, 8, 9, 10, 11, 12, 8, 13, 14, 2, 8, 5, 15, 8, 5, 16, 2, 14, 17, 8, 8, 18, 5, 19, 9, 20, 5, 13, 21, 2, 4, 22, 8, 2, 23, 5, 22, 8, 19, 2]\n",
            "Embedding: tensor([[-0.2754, -0.5631,  0.2379, -0.0427],\n",
            "        [ 0.0436, -0.2825,  0.3931, -0.8544],\n",
            "        [ 0.2185, -0.4871, -0.2213,  0.9765],\n",
            "        [-0.7237, -0.3949,  0.9497, -0.3000],\n",
            "        [-0.6019, -0.2202, -0.6530, -0.1429],\n",
            "        [ 0.2222,  0.0983, -0.1382, -0.2967],\n",
            "        [-0.0504, -0.5916, -0.2347,  0.2136],\n",
            "        [ 0.0436, -0.2825,  0.3931, -0.8544],\n",
            "        [-0.6019, -0.2202, -0.6530, -0.1429],\n",
            "        [ 0.0436, -0.2825,  0.3931, -0.8544]], device='cuda:0',\n",
            "       grad_fn=<IndexBackward0>)\n"
          ]
        },
        {
          "name": "stderr",
          "output_type": "stream",
          "text": [
            "C:\\Users\\jan\\AppData\\Local\\Temp\\ipykernel_19720\\2988991679.py:19: FutureWarning: `nn.init.normal` is now deprecated in favor of `nn.init.normal_`.\n",
            "  nn.init.normal(self.weights_torch, mean=0.0, std=self.embedding_dimensions ** (-0.5))\n"
          ]
        }
      ],
      "source": [
        "print(f\"Char tokens: {tokenize_char(data[ : 25])}\")\n",
        "print(f\"Word tokens: {tokenize_word(data[ : 25])}\")\n",
        "print(f\"nltk tokens: {word_tokenize(data[ : 25])}\")\n",
        "\n",
        "model_dimensions: int = 4\n",
        "\n",
        "my_embedder: Embedder = Embedder(tokenize_char(data), model_dimensions)\n",
        "encoded_50_char: List[int] = my_embedder.encode(tokenize_char(data[ : 50]))\n",
        "print(f\"50 Char tokens encoded: {encoded_50_char}\")\n",
        "print(f\"Embedding: {my_embedder.embedd_torch(tokenize_char(data[ : 10]))}\")"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 9,
      "id": "dc748cc8",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "dc748cc8",
        "outputId": "756681fa-ead8-4b9e-d03c-453eb402b95c"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "tensor([[ 0.0000,  1.0000,  0.0000,  1.0000],\n",
            "        [ 0.8415,  0.5403,  0.0100,  0.9999],\n",
            "        [ 0.9093, -0.4161,  0.0200,  0.9998],\n",
            "        [ 0.1411, -0.9900,  0.0300,  0.9996],\n",
            "        [-0.7568, -0.6536,  0.0400,  0.9992],\n",
            "        [-0.9589,  0.2837,  0.0500,  0.9988],\n",
            "        [-0.2794,  0.9602,  0.0600,  0.9982],\n",
            "        [ 0.6570,  0.7539,  0.0699,  0.9976],\n",
            "        [ 0.9894, -0.1455,  0.0799,  0.9968],\n",
            "        [ 0.4121, -0.9111,  0.0899,  0.9960]], device='cuda:0')\n",
            "torch.Size([10, 4])\n",
            "tensor([[-0.5507, -0.1263,  0.4758,  0.9147],\n",
            "        [ 0.9288, -0.0247,  0.7963, -0.7089],\n",
            "        [ 1.3464, -1.3903, -0.4225,  2.9528],\n",
            "        [-1.3063, -1.7798,  1.9294,  0.3996],\n",
            "        [-1.9607, -1.0941, -1.2659,  0.7134],\n",
            "        [-0.5146,  0.4803, -0.2264,  0.4053],\n",
            "        [-0.3802, -0.2230, -0.4095,  1.4255],\n",
            "        [ 0.7443,  0.1889,  0.8562, -0.7113],\n",
            "        [-0.2145, -0.5859, -1.2260,  0.7110],\n",
            "        [ 0.4994, -1.4761,  0.8761, -0.7129]], device='cuda:0',\n",
            "       grad_fn=<AddBackward0>)\n",
            "torch.Size([10, 4])\n"
          ]
        }
      ],
      "source": [
        "positional_encoder: PositionalEncoder = PositionalEncoder(model_dimensions, 10)\n",
        "print(positional_encoder.get_positional_matrix_torch())\n",
        "print(positional_encoder.get_positional_matrix_torch().shape)\n",
        "\n",
        "combined = positional_encoder.combine_embedding_and_positions_torch(\n",
        "    my_embedder.embedd_torch(tokenize_char(data[ : 10]))\n",
        ")\n",
        "print(combined)\n",
        "print(combined.shape)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 10,
      "id": "ca80f1fd",
      "metadata": {
        "id": "ca80f1fd"
      },
      "outputs": [],
      "source": [
        "class ScaledDotProductAttention(nn.Module):\n",
        "    def __init__(self, model_dimensions: int) -> None:\n",
        "        super().__init__()\n",
        "        self.model_dimensions: int               = model_dimensions\n",
        "        self.model_dimensions_sqrt: torch.Tensor = torch.sqrt(torch.tensor(self.model_dimensions, device=GLOBAL_DEVICE))\n",
        "\n",
        "        self.Q_weights: torch.Tensor = torch.rand(\n",
        "            self.model_dimensions, self.model_dimensions,\n",
        "            dtype=GLOBAL_DTYPE,\n",
        "            device=GLOBAL_DEVICE\n",
        "        )\n",
        "        self.K_weights: torch.Tensor = torch.rand(\n",
        "            self.model_dimensions, self.model_dimensions,\n",
        "            dtype=GLOBAL_DTYPE,\n",
        "            device=GLOBAL_DEVICE\n",
        "        )\n",
        "        self.V_weights: torch.Tensor = torch.rand(\n",
        "            self.model_dimensions, self.model_dimensions,\n",
        "            dtype=GLOBAL_DTYPE,\n",
        "            device=GLOBAL_DEVICE\n",
        "        )\n",
        "\n",
        "    # x is positionally encoded embedding\n",
        "    def attention_torch(self, x: torch.Tensor) -> torch.Tensor:\n",
        "        Q = torch.matmul(x, self.Q_weights)\n",
        "        K = torch.matmul(x, self.K_weights)\n",
        "        V = torch.matmul(x, self.V_weights)\n",
        "        # print(\"Q shape:\", Q.shape)\n",
        "        # print(\"K shape:\", K.shape)\n",
        "        # print(\"V shape:\", V.shape)\n",
        "\n",
        "        # i'll not apply mask for now\n",
        "        return torch.matmul(\n",
        "            torch.softmax(\n",
        "                torch.matmul(Q, K.T) / self.model_dimensions_sqrt,\n",
        "                # torch.matmul(Q, K.T),\n",
        "                dim=1\n",
        "            ),\n",
        "            V\n",
        "        )\n",
        "\n",
        "\n",
        "class MultiHeadAttention(nn.Module):\n",
        "    def __init__(self, model_dimensions: int, number_of_heads: int) -> None:\n",
        "        super().__init__()\n",
        "        self.model_dimensions: int   = model_dimensions\n",
        "        self.no_heads: int           = number_of_heads\n",
        "\n",
        "        self.d_k: int                = self.model_dimensions // self.no_heads\n",
        "        self.d_v: int                = self.model_dimensions // self.no_heads\n",
        "\n",
        "        # to be deleted\n",
        "        # self.q_mappings: nn.ModuleList = nn.ModuleList([\n",
        "        #     nn.Linear(self.model_dimensions, self.d_k, bias=False, device=GLOBAL_DEVICE)\n",
        "        #         for _ in range(self.no_heads)\n",
        "        # ])\n",
        "        # self.k_mappings: nn.ModuleList = nn.ModuleList([\n",
        "        #     nn.Linear(self.model_dimensions, self.d_k, bias=False, device=GLOBAL_DEVICE)\n",
        "        #         for _ in range(self.no_heads)\n",
        "        # ])\n",
        "        # self.v_mappings: nn.ModuleList = nn.ModuleList([\n",
        "        #     nn.Linear(self.model_dimensions, self.d_v, bias=False, device=GLOBAL_DEVICE)\n",
        "        #         for _ in range(self.no_heads)\n",
        "        # ])\n",
        "\n",
        "        # while mappings above are compliant with article, in order to parallelize the computing\n",
        "        # we can stack mappigs in another matrix, so instead of\n",
        "        # X @ Q_i = out_i ...\n",
        "        # we can multiply\n",
        "        # X @ [ Q_0, ..., Q_h ] -> out_0...h\n",
        "        # thus Q is of shape (model_d, model_d), because normally it'd be\n",
        "        # (model_d, d_k) = (model_d, model_d / heads); d_k * heads = model_d\n",
        "\n",
        "        self.q_mappings_for_parallel: nn.Linear = nn.Linear(self.model_dimensions, self.model_dimensions, bias=False, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "        self.k_mappings_for_parallel: nn.Linear = nn.Linear(self.model_dimensions, self.model_dimensions, bias=False, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "        self.v_mappings_for_parallel: nn.Linear = nn.Linear(self.model_dimensions, self.model_dimensions, bias=False, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "\n",
        "        self.model_dimensions_sqrt: torch.Tensor = torch.sqrt(torch.tensor(self.model_dimensions, device=GLOBAL_DEVICE))\n",
        "        self.d_k_sqrt: torch.Tensor              = torch.sqrt(torch.tensor(self.d_k, device=GLOBAL_DEVICE))\n",
        "\n",
        "        self.master_weights: nn.Linear = nn.Linear(\n",
        "            self.no_heads * self.d_v,\n",
        "            self.model_dimensions,\n",
        "            bias=False,\n",
        "            dtype=GLOBAL_DTYPE,\n",
        "            device=GLOBAL_DEVICE\n",
        "        )\n",
        "\n",
        "    def single_head_attention(self, x: torch.Tensor, index: int) -> torch.Tensor:\n",
        "        Q: torch.Tensor = self.q_mappings[index](x)\n",
        "        K: torch.Tensor = self.k_mappings[index](x)\n",
        "        V: torch.Tensor = self.v_mappings[index](x)\n",
        "\n",
        "        return torch.matmul(\n",
        "            torch.softmax(\n",
        "                torch.matmul(Q, K.transpose(-2, -1)) / self.d_k_sqrt,\n",
        "                dim = -1 # key token index (last one)\n",
        "            ),\n",
        "            V\n",
        "        )\n",
        "\n",
        "    # sequential\n",
        "    def forward_seq(self, x: torch.Tensor) -> torch.Tensor:\n",
        "        heads: List[torch.Tensor] = [\n",
        "            self.single_head_attention(x, i)\n",
        "                for i in range(self.no_heads)\n",
        "        ]\n",
        "\n",
        "        concatenated: torch.Tensor = torch.concat(heads, dim=-1)\n",
        "        output: torch.Tensor       = self.master_weights(concatenated)\n",
        "\n",
        "        return output\n",
        "\n",
        "    # parallelized\n",
        "    # I've split x to q, k, v inputs in order for this\n",
        "    # attention class to be reusable between both encoder and decoder\n",
        "    def forward(\n",
        "        self,\n",
        "        q_inputs: torch.Tensor,\n",
        "        k_inputs: torch.Tensor,\n",
        "        v_inputs: torch.Tensor,\n",
        "    ) -> torch.Tensor:\n",
        "        assert q_inputs.ndim == k_inputs.ndim == v_inputs.ndim == 3\n",
        "\n",
        "        # Keys and values must correspond to the same sequence\n",
        "        assert k_inputs.shape == v_inputs.shape\n",
        "\n",
        "        # Batch sizes must match\n",
        "        assert q_inputs.shape[0] == k_inputs.shape[0]\n",
        "\n",
        "        # Input embedding dimensions must match\n",
        "        assert q_inputs.shape[-1] == k_inputs.shape[-1] == self.model_dimensions\n",
        "\n",
        "        batch_size, q_length, dimensions = q_inputs.shape\n",
        "        kv_length: int                   = k_inputs.shape[1]\n",
        "\n",
        "        Q: torch.Tensor = self.q_mappings_for_parallel(q_inputs)\n",
        "        K: torch.Tensor = self.k_mappings_for_parallel(k_inputs)\n",
        "        V: torch.Tensor = self.v_mappings_for_parallel(v_inputs)\n",
        "\n",
        "        Q = Q.reshape(batch_size, q_length, self.no_heads, self.d_k).transpose(1, 2)\n",
        "        K = K.reshape(batch_size, kv_length, self.no_heads, self.d_k).transpose(1, 2)\n",
        "        V = V.reshape(batch_size, kv_length, self.no_heads, self.d_v).transpose(1, 2)\n",
        "\n",
        "        heads: torch.Tensor = torch.matmul(\n",
        "            torch.softmax(\n",
        "                torch.matmul(Q, K.transpose(-2, -1)) / self.d_k_sqrt,\n",
        "                dim = -1\n",
        "            ),\n",
        "            V\n",
        "        )\n",
        "\n",
        "        concatenated: torch.Tensor = heads.transpose(1, 2).reshape(batch_size, q_length, dimensions)\n",
        "        output: torch.Tensor       = self.master_weights(concatenated)\n",
        "\n",
        "        return output"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 11,
      "id": "85dd0c1d",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "85dd0c1d",
        "outputId": "752d1eb2-0c21-4a04-b405-34309651455f"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "tensor([[ 0.3230,  0.3719,  0.5521, -0.0684],\n",
            "        [ 0.3688,  0.4496,  0.5348,  0.0265],\n",
            "        [ 0.5829,  0.8627,  0.8149,  0.2738],\n",
            "        [ 0.1689,  0.0440,  0.2797, -0.2801],\n",
            "        [-1.7402, -2.8533, -1.6727, -1.9253],\n",
            "        [-0.1234, -0.3584,  0.0392, -0.5131],\n",
            "        [ 0.2774,  0.2936,  0.4783, -0.0821],\n",
            "        [ 0.3514,  0.4214,  0.5335, -0.0078],\n",
            "        [-0.6009, -1.1107, -0.5047, -0.9289],\n",
            "        [ 0.1134, -0.0223,  0.1814, -0.2637]], device='cuda:0',\n",
            "       grad_fn=<MmBackward0>)\n",
            "shape: torch.Size([2, 10, 4])\n",
            "tensor([[[-0.1649, -0.1353, -0.0918,  0.0972],\n",
            "         [-0.1245, -0.1107, -0.0705,  0.0873],\n",
            "         [-0.1766, -0.1535, -0.1376,  0.1427],\n",
            "         [-0.1659, -0.1535, -0.0652,  0.0801],\n",
            "         [-0.3298, -0.2724, -0.0170,  0.0428],\n",
            "         [-0.1745, -0.1454, -0.0794,  0.0873],\n",
            "         [-0.2011, -0.1652, -0.0893,  0.0962],\n",
            "         [-0.1188, -0.1034, -0.0763,  0.0899],\n",
            "         [-0.2589, -0.2149, -0.0506,  0.0708],\n",
            "         [-0.1748, -0.1702, -0.0251,  0.0582]],\n",
            "\n",
            "        [[-0.1649, -0.1353, -0.0918,  0.0972],\n",
            "         [-0.1245, -0.1107, -0.0705,  0.0873],\n",
            "         [-0.1766, -0.1535, -0.1376,  0.1427],\n",
            "         [-0.1659, -0.1535, -0.0652,  0.0801],\n",
            "         [-0.3298, -0.2724, -0.0170,  0.0428],\n",
            "         [-0.1745, -0.1454, -0.0794,  0.0873],\n",
            "         [-0.2011, -0.1652, -0.0893,  0.0962],\n",
            "         [-0.1188, -0.1034, -0.0763,  0.0899],\n",
            "         [-0.2589, -0.2149, -0.0506,  0.0708],\n",
            "         [-0.1748, -0.1702, -0.0251,  0.0582]]], device='cuda:0',\n",
            "       grad_fn=<UnsafeViewBackward0>)\n"
          ]
        }
      ],
      "source": [
        "sdpa: ScaledDotProductAttention = ScaledDotProductAttention(model_dimensions)\n",
        "attention_output: torch.Tensor = sdpa.attention_torch(combined)\n",
        "print(attention_output)\n",
        "\n",
        "mha: MultiHeadAttention = MultiHeadAttention(model_dimensions, 2)\n",
        "combined_double: torch.Tensor = torch.Tensor(2, *combined.shape).to(GLOBAL_DEVICE)\n",
        "combined_double = torch.as_tensor(combined_double, dtype=GLOBAL_DTYPE)\n",
        "combined_double[0] = combined\n",
        "combined_double[1] = combined\n",
        "print(\"shape:\", combined_double.shape)\n",
        "mh_attention_output: torch.Tensor = mha.forward(combined_double, combined_double, combined_double)\n",
        "print(mh_attention_output)\n"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 12,
      "id": "69a1bb45",
      "metadata": {
        "id": "69a1bb45"
      },
      "outputs": [],
      "source": [
        "class EncoderLayer(nn.Module):\n",
        "    def __init__(self, model_dimensions: int, heads: int, ff_width: int, dropout_p: float) -> None:\n",
        "        super().__init__()\n",
        "        self.model_dimensions: int = model_dimensions\n",
        "        self.heads: int            = heads\n",
        "        self.ff_width: int         = ff_width\n",
        "        self.dropout_p: float      = dropout_p\n",
        "\n",
        "        self.multi_head_attention: MultiHeadAttention = MultiHeadAttention(model_dimensions, heads)\n",
        "        self.feed_forward_part: nn.Sequential         = nn.Sequential(\n",
        "            nn.Linear(self.model_dimensions, self.ff_width, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE),\n",
        "            nn.ReLU(),\n",
        "            nn.Linear(self.ff_width, self.model_dimensions, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "        )\n",
        "\n",
        "        self.dropout: nn.Dropout                = nn.Dropout(self.dropout_p)\n",
        "        self.layer_norm_attention: nn.LayerNorm = nn.LayerNorm(self.model_dimensions, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "        self.layer_norm_ff_net: nn.LayerNorm    = nn.LayerNorm(self.model_dimensions, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "\n",
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n",
        "        multi_head_output: torch.Tensor          = self.multi_head_attention(x, x, x)\n",
        "        sub_layer_mult_head_output: torch.Tensor = self.layer_norm_attention(\n",
        "            self.dropout(multi_head_output) + x\n",
        "        )\n",
        "\n",
        "        ff_output: torch.Tensor           = self.feed_forward_part(sub_layer_mult_head_output)\n",
        "        sub_layer_ff_output: torch.Tensor = self.layer_norm_ff_net(\n",
        "            sub_layer_mult_head_output + self.dropout(ff_output)\n",
        "        )\n",
        "\n",
        "        return sub_layer_ff_output"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 13,
      "id": "5aafc333",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "5aafc333",
        "outputId": "ca0836ec-91a9-4c5b-df32-da2058f0d480"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "torch.Size([2, 10, 4])\n"
          ]
        }
      ],
      "source": [
        "encoder: EncoderLayer = EncoderLayer(4, 2, 128, 0.1).to(GLOBAL_DEVICE)\n",
        "print(encoder(combined_double).shape)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 14,
      "id": "8a18e087",
      "metadata": {
        "id": "8a18e087"
      },
      "outputs": [],
      "source": [
        "class MaskedMultiHeadAttention(nn.Module):\n",
        "    def __init__(self, model_dimensions: int, number_of_heads: int) -> None:\n",
        "        super().__init__()\n",
        "        self.model_dimensions: int   = model_dimensions\n",
        "        self.no_heads: int           = number_of_heads\n",
        "\n",
        "        self.d_k: int                = self.model_dimensions // self.no_heads\n",
        "        self.d_v: int                = self.model_dimensions // self.no_heads\n",
        "\n",
        "        # while mappings above are compliant with article, in order to parallelize the computing\n",
        "        # we can stack mappigs in another matrix, so instead of\n",
        "        # X @ Q_i = out_i ...\n",
        "        # we can multiply\n",
        "        # X @ [ Q_0, ..., Q_h ] -> out_0...h\n",
        "        # thus Q is of shape (model_d, model_d), because normally it'd be\n",
        "        # (model_d, d_k) = (model_d, model_d / heads); d_k * heads = model_d\n",
        "\n",
        "        self.q_mappings_for_parallel: nn.Linear = nn.Linear(self.model_dimensions, self.model_dimensions, bias=False, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "        self.k_mappings_for_parallel: nn.Linear = nn.Linear(self.model_dimensions, self.model_dimensions, bias=False, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "        self.v_mappings_for_parallel: nn.Linear = nn.Linear(self.model_dimensions, self.model_dimensions, bias=False, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "\n",
        "        self.model_dimensions_sqrt: torch.Tensor = torch.sqrt(torch.tensor(self.model_dimensions, device=GLOBAL_DEVICE))\n",
        "        self.d_k_sqrt: torch.Tensor              = torch.sqrt(torch.tensor(self.d_k, device=GLOBAL_DEVICE))\n",
        "\n",
        "        self.master_weights: nn.Linear = nn.Linear(\n",
        "            self.no_heads * self.d_v,\n",
        "            self.model_dimensions,\n",
        "            bias=False,\n",
        "            dtype=GLOBAL_DTYPE,\n",
        "            device=GLOBAL_DEVICE\n",
        "        )\n",
        "\n",
        "    # parallelized\n",
        "    # I've split x to q, k, v inputs in order for this\n",
        "    # attention class to be reusable between both encoder and decoder\n",
        "    def forward(\n",
        "        self,\n",
        "        q_inputs: torch.Tensor,\n",
        "        k_inputs: torch.Tensor,\n",
        "        v_inputs: torch.Tensor,\n",
        "    ) -> torch.Tensor:\n",
        "        assert q_inputs.ndim == k_inputs.ndim == v_inputs.ndim == 3\n",
        "\n",
        "        # Keys and values must correspond to the same sequence\n",
        "        assert k_inputs.shape == v_inputs.shape\n",
        "\n",
        "        # Batch sizes must match\n",
        "        assert q_inputs.shape[0] == k_inputs.shape[0]\n",
        "\n",
        "        # Input embedding dimensions must match\n",
        "        assert q_inputs.shape[-1] == k_inputs.shape[-1] == self.model_dimensions\n",
        "\n",
        "        batch_size, q_length, dimensions = q_inputs.shape\n",
        "        kv_length: int                   = k_inputs.shape[1]\n",
        "\n",
        "        Q: torch.Tensor = self.q_mappings_for_parallel(q_inputs)\n",
        "        K: torch.Tensor = self.k_mappings_for_parallel(k_inputs)\n",
        "        V: torch.Tensor = self.v_mappings_for_parallel(v_inputs)\n",
        "\n",
        "        Q = Q.reshape(batch_size, q_length, self.no_heads, self.d_k).transpose(1, 2)\n",
        "        K = K.reshape(batch_size, kv_length, self.no_heads, self.d_k).transpose(1, 2)\n",
        "        V = V.reshape(batch_size, kv_length, self.no_heads, self.d_v).transpose(1, 2)\n",
        "\n",
        "        scores: torch.Tensor = torch.matmul(Q, K.transpose(-2, -1))\n",
        "        mask: torch.Tensor   = torch.triu(\n",
        "            torch.ones(\n",
        "                scores.shape[-2],\n",
        "                scores.shape[-1],\n",
        "                dtype=torch.bool,\n",
        "                device=GLOBAL_DEVICE\n",
        "            ),\n",
        "            diagonal=1 + kv_length - q_length\n",
        "        )\n",
        "        scores = scores.masked_fill(mask, float(\"-inf\"))\n",
        "\n",
        "        heads: torch.Tensor = torch.matmul(\n",
        "            torch.softmax(\n",
        "                scores / self.d_k_sqrt,\n",
        "                dim = -1\n",
        "            ),\n",
        "            V\n",
        "        )\n",
        "\n",
        "        concatenated: torch.Tensor = heads.transpose(1, 2).reshape(batch_size, q_length, dimensions)\n",
        "        output: torch.Tensor       = self.master_weights(concatenated)\n",
        "\n",
        "        return output"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 15,
      "id": "414f8ebb",
      "metadata": {
        "id": "414f8ebb"
      },
      "outputs": [],
      "source": [
        "class DecoderLayer(nn.Module):\n",
        "    def __init__(self, model_dimensions: int, heads: int, ff_width: int, dropout_p: float) -> None:\n",
        "        super().__init__()\n",
        "        self.model_dimensions: int = model_dimensions\n",
        "        self.heads: int            = heads\n",
        "        self.ff_width: int         = ff_width\n",
        "        self.dropout_p: float      = dropout_p\n",
        "\n",
        "        self.masked_multi_head_attention: MaskedMultiHeadAttention = MaskedMultiHeadAttention(\n",
        "            self.model_dimensions, self.heads\n",
        "        )\n",
        "\n",
        "        self.multi_head_attention: MultiHeadAttention = MultiHeadAttention(model_dimensions, heads)\n",
        "        self.feed_forward_part: nn.Sequential         = nn.Sequential(\n",
        "            nn.Linear(self.model_dimensions, self.ff_width, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE),\n",
        "            nn.ReLU(),\n",
        "            nn.Linear(self.ff_width, self.model_dimensions, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "        )\n",
        "\n",
        "        self.dropout: nn.Dropout                       = nn.Dropout(self.dropout_p)\n",
        "        self.layer_masked_norm_attention: nn.LayerNorm = nn.LayerNorm(self.model_dimensions, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "        self.layer_norm_attention: nn.LayerNorm        = nn.LayerNorm(self.model_dimensions, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "        self.layer_norm_ff_net: nn.LayerNorm           = nn.LayerNorm(self.model_dimensions, dtype=GLOBAL_DTYPE, device=GLOBAL_DEVICE)\n",
        "\n",
        "    def forward(self, decoder_input: torch.Tensor, encoder_output: torch.Tensor) -> torch.Tensor:\n",
        "        masked_mult_head_output: torch.Tensor           = self.masked_multi_head_attention(decoder_input, decoder_input, decoder_input)\n",
        "        sub_layer_masked_mult_head_output: torch.Tensor = self.layer_masked_norm_attention(\n",
        "            self.dropout(masked_mult_head_output) + decoder_input\n",
        "        )\n",
        "\n",
        "        multi_head_output: torch.Tensor          = self.multi_head_attention(sub_layer_masked_mult_head_output, encoder_output, encoder_output)\n",
        "        sub_layer_mult_head_output: torch.Tensor = self.layer_norm_attention(\n",
        "            self.dropout(multi_head_output) + sub_layer_masked_mult_head_output\n",
        "        )\n",
        "\n",
        "        ff_output: torch.Tensor           = self.feed_forward_part(sub_layer_mult_head_output)\n",
        "        sub_layer_ff_output: torch.Tensor = self.layer_norm_ff_net(\n",
        "            sub_layer_mult_head_output + self.dropout(ff_output)\n",
        "        )\n",
        "\n",
        "        return sub_layer_ff_output"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 16,
      "id": "e596b6bd",
      "metadata": {
        "id": "e596b6bd"
      },
      "outputs": [],
      "source": [
        "class Transformer(nn.Module):\n",
        "    # def __init__(self, model_dimensions: int, heads: int, ff_width: int, dropout_p: float, embedder: Embedder, context_window_size: int) -> None:\n",
        "    def __init__(self, heads: int, ff_width: int, dropout_p: float, embedder: Embedder, context_window_size: int) -> None:\n",
        "        super().__init__()\n",
        "        self.model_dimensions: int                 = embedder.embedding_dimensions\n",
        "        self.heads: int                            = heads\n",
        "        self.ff_width: int                         = ff_width\n",
        "        self.dropout_p: float                      = dropout_p\n",
        "        self.embedder: Embedder                    = embedder\n",
        "        self.positional_encoder: PositionalEncoder = PositionalEncoder(self.model_dimensions, context_window_size)\n",
        "        self.embedding_dropout: nn.Dropout         = nn.Dropout(self.dropout_p)\n",
        "\n",
        "        self.encoders: nn.Sequential = nn.Sequential(\n",
        "            EncoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            EncoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            EncoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            EncoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            EncoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            EncoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p)\n",
        "        )\n",
        "\n",
        "        self.decoders: nn.ModuleList = nn.ModuleList([\n",
        "            DecoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            DecoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            DecoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            DecoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            DecoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p),\n",
        "            DecoderLayer(self.model_dimensions, self.heads, self.ff_width, self.dropout_p)\n",
        "        ])\n",
        "\n",
        "        self.linear_output_mapping: nn.Linear = nn.Linear(\n",
        "            self.model_dimensions,\n",
        "            self.embedder.total_tokens(),\n",
        "            bias=False,\n",
        "            device=GLOBAL_DEVICE,\n",
        "            dtype=GLOBAL_DTYPE\n",
        "        )\n",
        "        self.softmax: nn.Softmax              = nn.Softmax(dim = -1) # using cross entropy loss, so this is only for inference\n",
        "\n",
        "        # make weights shared\n",
        "        self.linear_output_mapping.weight = self.embedder.weights_torch\n",
        "\n",
        "    # source and target shall be a token IDs\n",
        "    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:\n",
        "        source = self.embedding_dropout(\n",
        "            self.positional_encoder(self.embedder(source))\n",
        "        )\n",
        "\n",
        "        target = self.embedding_dropout(\n",
        "            self.positional_encoder(self.embedder(target))\n",
        "        )\n",
        "\n",
        "\n",
        "        encoders_output: torch.Tensor = self.encoders(source)\n",
        "\n",
        "        decoder_output: torch.Tensor = target\n",
        "        for decoder in self.decoders:\n",
        "            decoder_output: torch.Tensor = decoder(decoder_output, encoders_output)\n",
        "\n",
        "        return self.linear_output_mapping(decoder_output)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 17,
      "id": "5dfdba7d",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "5dfdba7d",
        "outputId": "91fb84f5-2fe4-4899-8f5f-15006d6bad74"
      },
      "outputs": [
        {
          "name": "stderr",
          "output_type": "stream",
          "text": [
            "C:\\Users\\jan\\AppData\\Local\\Temp\\ipykernel_19720\\2988991679.py:19: FutureWarning: `nn.init.normal` is now deprecated in favor of `nn.init.normal_`.\n",
            "  nn.init.normal(self.weights_torch, mean=0.0, std=self.embedding_dimensions ** (-0.5))\n"
          ]
        },
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "torch.Size([128, 20, 65])\n"
          ]
        }
      ],
      "source": [
        "embedder: Embedder = Embedder(tokenize_char(data), 128)\n",
        "\n",
        "transformer: Transformer = Transformer(4, 512, 0.01, embedder, 1024).to(device=GLOBAL_DEVICE, dtype=GLOBAL_DTYPE)\n",
        "\n",
        "source = torch.randint(\n",
        "    low=0,\n",
        "    high=embedder.total_tokens(),\n",
        "    size = (embedder.embedding_dimensions, 32),\n",
        "    device=GLOBAL_DEVICE,\n",
        "    dtype=torch.int\n",
        ")\n",
        "\n",
        "target = torch.randint(\n",
        "    low=0,\n",
        "    high=embedder.total_tokens(),\n",
        "    size = (embedder.embedding_dimensions, 20),\n",
        "    device=GLOBAL_DEVICE,\n",
        "    dtype=torch.int\n",
        ")\n",
        "\n",
        "output = transformer(source, target)\n",
        "\n",
        "print(output.shape)\n"
      ]
    },
    {
      "cell_type": "markdown",
      "id": "t6F9mfQoEQaU",
      "metadata": {
        "id": "t6F9mfQoEQaU"
      },
      "source": [
        "# TRANSFORMER TRAINING\n"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 18,
      "id": "6rI-f2CSEV4k",
      "metadata": {
        "id": "6rI-f2CSEV4k"
      },
      "outputs": [],
      "source": [
        "# article parameters\n",
        "MODEL_D: int        = 512\n",
        "FF_WIDTH: int       = 2048\n",
        "HEADS: int          = 8\n",
        "DROPOUT_P: float    = 0.1\n",
        "\n",
        "# optimizer params\n",
        "BETA_1: float     = 0.9\n",
        "BETA_2: float     = 0.98\n",
        "EPSILON: float    = 10e-9\n",
        "WARMUP_STEPS: int = 4_000\n",
        "\n",
        "CONTEXT_WINDOW: int = 1024\n",
        "\n",
        "json_path: pathlib.Path   = pathlib.Path(\"progress.json\")\n",
        "tokenized_text: List[str] = tokenize_char(data)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 19,
      "id": "2067ubRCJmyn",
      "metadata": {
        "id": "2067ubRCJmyn"
      },
      "outputs": [],
      "source": [
        "def make_dataset(\n",
        "    tokens: torch.Tensor,\n",
        "    source_size: int,\n",
        "    target_size: int,\n",
        "    stride: int\n",
        ") -> TensorDataset:\n",
        "    windows: torch.Tensor        = tokens.unfold(0, source_size + target_size, stride)\n",
        "    source: torch.Tensor         = windows[:, : source_size]\n",
        "    decoder_input: torch.Tensor  = windows[:, source_size - 1 : -1]\n",
        "    labels: torch.Tensor         = windows[:, source_size : ]\n",
        "\n",
        "    return TensorDataset(source, decoder_input, labels)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 20,
      "id": "tEgDTx96Kv4E",
      "metadata": {
        "id": "tEgDTx96Kv4E"
      },
      "outputs": [],
      "source": [
        "SOURCE_SIZE: int = 128\n",
        "TARGET_SIZE: int = 64\n",
        "BATCH_SIZE: int  = 32\n",
        "\n",
        "tokens: torch.Tensor = torch.tensor(embedder.encode(tokenized_text), dtype=torch.long, device=GLOBAL_DEVICE)\n",
        "test_start: int      = int(0.9 * len(tokens))\n",
        "val_start: int       = int(0.9 * test_start)\n",
        "\n",
        "train_dataset: TensorDataset = make_dataset(\n",
        "    tokens[ : val_start],\n",
        "    SOURCE_SIZE,\n",
        "    TARGET_SIZE,\n",
        "    64\n",
        ")\n",
        "\n",
        "val_dataset: TensorDataset   = make_dataset(\n",
        "    tokens[val_start : test_start],\n",
        "    SOURCE_SIZE,\n",
        "    TARGET_SIZE,\n",
        "    TARGET_SIZE\n",
        ")\n",
        "\n",
        "test_dataset: TensorDataset  = make_dataset(\n",
        "    tokens[test_start : ],\n",
        "    SOURCE_SIZE,\n",
        "    TARGET_SIZE,\n",
        "    TARGET_SIZE\n",
        ")\n",
        "\n",
        "train_loader: DataLoader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)\n",
        "val_loader: DataLoader   = DataLoader(val_dataset, batch_size=BATCH_SIZE)\n",
        "test_loader: DataLoader  = DataLoader(test_dataset, batch_size=BATCH_SIZE)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 21,
      "id": "HDA1el9QGQig",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "HDA1el9QGQig",
        "outputId": "21076a55-762a-44d4-d6cb-71cb982277db"
      },
      "outputs": [
        {
          "name": "stderr",
          "output_type": "stream",
          "text": [
            "C:\\Users\\jan\\AppData\\Local\\Temp\\ipykernel_19720\\2988991679.py:19: FutureWarning: `nn.init.normal` is now deprecated in favor of `nn.init.normal_`.\n",
            "  nn.init.normal(self.weights_torch, mean=0.0, std=self.embedding_dimensions ** (-0.5))\n"
          ]
        }
      ],
      "source": [
        "embedder    = Embedder(tokenized_text, MODEL_D)\n",
        "transformer = Transformer(HEADS, FF_WIDTH, DROPOUT_P, embedder, CONTEXT_WINDOW)\n",
        "\n",
        "# my smaller parameters\n",
        "# embedder    = Embedder(tokenized_text, 256)\n",
        "# transformer = Transformer(HEADS, 1024, DROPOUT_P, embedder, CONTEXT_WINDOW)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 22,
      "id": "91791d60",
      "metadata": {
        "id": "91791d60"
      },
      "outputs": [],
      "source": [
        "def training_loop(\n",
        "    my_nn: nn.Module,\n",
        "    data_loader: DataLoader,\n",
        "    optimizer: Optional[torch.optim.Optimizer] = None,\n",
        ") -> Dict[str, float]:\n",
        "    training: bool = optimizer is not None\n",
        "    my_nn.train(training)\n",
        "\n",
        "    loss_function: nn.CrossEntropyLoss = nn.CrossEntropyLoss()\n",
        "\n",
        "    total_loss: float = 0.0\n",
        "    correct_hits: int = 0\n",
        "    total_chars: int  = 0\n",
        "\n",
        "    with torch.set_grad_enabled(training):\n",
        "        for source, decoder_input, labels in data_loader:\n",
        "            # source = source.to(GLOBAL_DEVICE)\n",
        "            # decoder_input = decoder_input.to(GLOBAL_DEVICE)\n",
        "            # labels = labels.to(GLOBAL_DEVICE)\n",
        "\n",
        "            prediction = my_nn(source, decoder_input)\n",
        "            loss = loss_function(prediction.flatten(0, 1), labels.flatten())\n",
        "\n",
        "            if optimizer is not None:\n",
        "                optimizer.zero_grad()\n",
        "                loss.backward()\n",
        "                nn.utils.clip_grad_norm_(my_nn.parameters(), 1.0)\n",
        "                optimizer.step()\n",
        "\n",
        "            total_loss += loss.item() * labels.numel()\n",
        "            correct_hits += (prediction.argmax(dim=-1) == labels).sum().item()\n",
        "            total_chars += labels.numel()\n",
        "\n",
        "    return {\"loss\": total_loss / total_chars, \"accuracy\": correct_hits / total_chars}"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 23,
      "id": "er4yv5qPMS_B",
      "metadata": {
        "id": "er4yv5qPMS_B"
      },
      "outputs": [],
      "source": [
        "def save_progress(\n",
        "    my_nn: nn.Module,\n",
        "    optimizer: torch.optim.Optimizer,\n",
        "    name: str,\n",
        "    train: Dict[str, float],\n",
        "    val: Dict[str, float],\n",
        ") -> int:\n",
        "    checkpoint: Dict[str, Dict] = {\"model\": my_nn.state_dict(), \"optimizer\": optimizer.state_dict()}\n",
        "    torch.save(checkpoint, f\"{name}.pt\")\n",
        "\n",
        "    progress = json.loads(json_path.read_text()) if json_path.exists() else {}\n",
        "    if name not in progress:\n",
        "        progress[name] = []\n",
        "\n",
        "    progress[name].append({\"train\": train, \"val\": val})\n",
        "    json_path.write_text(json.dumps(progress, indent=4))\n",
        "    return len(progress[name])"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 24,
      "id": "2jPKHj83MiNX",
      "metadata": {
        "id": "2jPKHj83MiNX"
      },
      "outputs": [],
      "source": [
        "def run_training(my_nn: nn.Module, name: str, epochs: int) -> None:\n",
        "    optimizer = torch.optim.Adam(my_nn.parameters(), lr=1e-4, betas=(BETA_1, BETA_2), eps=EPSILON)\n",
        "\n",
        "    model_path = pathlib.Path(f\"{name}.pt\")\n",
        "    if model_path.exists():\n",
        "        checkpoint = torch.load(model_path, map_location=GLOBAL_DEVICE, weights_only=True)\n",
        "        my_nn.load_state_dict(checkpoint[\"model\"])\n",
        "        optimizer.load_state_dict(checkpoint[\"optimizer\"])\n",
        "\n",
        "    for epoch_no in range(epochs):\n",
        "        train = training_loop(my_nn, train_loader, optimizer)\n",
        "        val   = training_loop(my_nn, val_loader)\n",
        "        epoch = save_progress(my_nn, optimizer, name, train, val)\n",
        "\n",
        "        print(\n",
        "            f\"{name} | Epoch {epoch_no + 1} | \"\n",
        "            f\"Train loss {train['loss']:.4f}, accuracy {train['accuracy']:.2%} | \"\n",
        "            f\"Val loss {val['loss']:.4f}, accuracy {val['accuracy']:.2%}\"\n",
        "        )"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 25,
      "id": "fbeW4CzqMztV",
      "metadata": {
        "id": "fbeW4CzqMztV"
      },
      "outputs": [],
      "source": [
        "def plot_history() -> None:\n",
        "    progress = json.loads(json_path.read_text())\n",
        "    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))\n",
        "\n",
        "    for i, (name, history) in enumerate(progress.items()):\n",
        "        epochs = range(1, len(history) + 1)\n",
        "        for split, style in [(\"train\", \"o-\"), (\"val\", \"s--\")]:\n",
        "            losses = [row[split][\"loss\"] for row in history]\n",
        "            accuracies = [100 * row[split][\"accuracy\"] for row in history]\n",
        "            label = f\"{name} {split}\"\n",
        "            for ax, values in [(ax_loss, losses), (ax_acc, accuracies)]:\n",
        "                ax.plot(epochs, values, style, color=f\"C{i}\", label=label,\n",
        "                        markersize=5 if split == \"train\" else 8,\n",
        "                        fillstyle=\"full\" if split == \"train\" else \"none\")\n",
        "\n",
        "    ax_loss.set_ylabel(\"Cross-entropy loss\")\n",
        "    ax_acc.set_ylabel(\"Character accuracy (%)\")\n",
        "    ax_acc.set_ylim(0, 100)\n",
        "    for ax in (ax_loss, ax_acc):\n",
        "        ax.set_xlabel(\"Epoch\")\n",
        "        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))\n",
        "        ax.grid(alpha=0.3)\n",
        "        ax.legend()\n",
        "\n",
        "    fig.tight_layout()\n",
        "    plt.show()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 26,
      "id": "NKlJW6_pM4v8",
      "metadata": {
        "id": "NKlJW6_pM4v8"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "bigger_custom | Epoch 1 | Train loss 2.5289, accuracy 28.75% | Val loss 2.1686, accuracy 36.41%\n",
            "bigger_custom | Epoch 2 | Train loss 1.9825, accuracy 41.33% | Val loss 1.9066, accuracy 42.96%\n",
            "bigger_custom | Epoch 3 | Train loss 1.7804, accuracy 46.81% | Val loss 1.7897, accuracy 46.71%\n",
            "bigger_custom | Epoch 4 | Train loss 1.6651, accuracy 49.82% | Val loss 1.7040, accuracy 49.15%\n",
            "bigger_custom | Epoch 5 | Train loss 1.5862, accuracy 51.88% | Val loss 1.6565, accuracy 50.56%\n",
            "bigger_custom | Epoch 6 | Train loss 1.5288, accuracy 53.30% | Val loss 1.6137, accuracy 51.74%\n",
            "bigger_custom | Epoch 7 | Train loss 1.4848, accuracy 54.47% | Val loss 1.5948, accuracy 52.48%\n",
            "bigger_custom | Epoch 8 | Train loss 1.4477, accuracy 55.52% | Val loss 1.5792, accuracy 53.08%\n",
            "bigger_custom | Epoch 9 | Train loss 1.4148, accuracy 56.33% | Val loss 1.5656, accuracy 53.07%\n",
            "bigger_custom | Epoch 10 | Train loss 1.3867, accuracy 57.05% | Val loss 1.5429, accuracy 53.89%\n",
            "bigger_custom | Epoch 11 | Train loss 1.3601, accuracy 57.70% | Val loss 1.5461, accuracy 54.26%\n",
            "bigger_custom | Epoch 12 | Train loss 1.3375, accuracy 58.27% | Val loss 1.5408, accuracy 54.28%\n",
            "bigger_custom | Epoch 13 | Train loss 1.3145, accuracy 58.91% | Val loss 1.5264, accuracy 54.67%\n",
            "bigger_custom | Epoch 14 | Train loss 1.2934, accuracy 59.48% | Val loss 1.5239, accuracy 54.92%\n",
            "bigger_custom | Epoch 15 | Train loss 1.2713, accuracy 60.09% | Val loss 1.5413, accuracy 54.87%\n",
            "bigger_custom | Epoch 16 | Train loss 1.2515, accuracy 60.57% | Val loss 1.5315, accuracy 54.81%\n",
            "bigger_custom | Epoch 17 | Train loss 1.2309, accuracy 61.16% | Val loss 1.5310, accuracy 55.01%\n",
            "bigger_custom | Epoch 18 | Train loss 1.2108, accuracy 61.71% | Val loss 1.5443, accuracy 54.80%\n",
            "bigger_custom | Epoch 19 | Train loss 1.1900, accuracy 62.30% | Val loss 1.5447, accuracy 55.04%\n",
            "bigger_custom | Epoch 20 | Train loss 1.1701, accuracy 62.83% | Val loss 1.5626, accuracy 55.03%\n"
          ]
        }
      ],
      "source": [
        "run_training(transformer, name=\"bigger_custom\", epochs=20)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 27,
      "id": "d9o84mxqNMk0",
      "metadata": {
        "id": "d9o84mxqNMk0"
      },
      "outputs": [
        {
          "data": {
            "image/png": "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",
            "text/plain": [
              "<Figure size 1200x400 with 2 Axes>"
            ]
          },
          "metadata": {},
          "output_type": "display_data"
        }
      ],
      "source": [
        "plot_history()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 28,
      "id": "c705b519",
      "metadata": {},
      "outputs": [],
      "source": [
        "@torch.inference_mode()\n",
        "def generate(\n",
        "    model: Transformer,\n",
        "    prompt: str,\n",
        "    length: int = 200,\n",
        "    temperature: float = 0.8\n",
        ") -> str:\n",
        "    model.eval()\n",
        "    result: str = prompt\n",
        "\n",
        "    for offset in range(0, length, TARGET_SIZE):\n",
        "        source = torch.tensor(\n",
        "            [model.embedder.encode(list(result[-SOURCE_SIZE : ]))],\n",
        "            dtype=torch.long,\n",
        "            device=GLOBAL_DEVICE\n",
        "        )\n",
        "\n",
        "        decoder_input: torch.Tensor = source[:, -1:]\n",
        "\n",
        "        for _ in range(min(TARGET_SIZE, length - offset)):\n",
        "            prediction: torch.Tensor = model(source, decoder_input)\n",
        "            logits: torch.Tensor     = prediction[:, -1, :]\n",
        "\n",
        "            probabilities: torch.Tensor = torch.softmax(\n",
        "                logits / temperature, dim=-1\n",
        "            )\n",
        "\n",
        "            next_token: torch.Tensor    = torch.multinomial(probabilities, 1)\n",
        "            decoder_input               = torch.cat(\n",
        "                [decoder_input, next_token], dim=1\n",
        "            )\n",
        "\n",
        "        result += \"\".join(\n",
        "            model.embedder.decode(decoder_input[0, 1:].tolist())\n",
        "        )\n",
        "\n",
        "    return result"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 29,
      "id": "ee812253",
      "metadata": {},
      "outputs": [],
      "source": [
        "def load_model(model: nn.Module, path: str) -> nn.Module:\n",
        "    checkpoint = torch.load(\n",
        "        path, map_location=GLOBAL_DEVICE, weights_only=True\n",
        "    )\n",
        "    model.load_state_dict(checkpoint.get(\"model\", checkpoint))\n",
        "    return model.eval()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 30,
      "id": "lo4cQj44OMXx",
      "metadata": {
        "id": "lo4cQj44OMXx"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "<input>\n",
            "To be, or not to be, that is the\n",
            "</input>\n",
            "<answer>\n",
            "\n",
            "seemed strength and as nothing may be at in\n",
            "lay self to the eary three-pleased eyes; and\n",
            "prepare not in byour: better in this s, when Clifford did\n",
            "re\n",
            "</answer>\n",
            "<input>\n",
            "KING RICHARD III: My kingdom falls, my soldiers flee, And all my friends have turned against me.  QUEEN ELIZABETH:\n",
            "</input>\n",
            "<answer>\n",
            "\n",
            "You can see the king here is this make thee,\n",
            "To be gone by a hart kiss thy name is Richmond:\n",
            "The say is the wondering God's thrts away\n",
            "Should not set\n",
            "</answer>\n",
            "<input>\n",
            "ROMEO: What dost thou think of artificial intelligence?  JULIET:\n",
            "</input>\n",
            "<answer>\n",
            "\n",
            "I do please the ground; speak not a gentleman\n",
            "And with him in triporror till be of this state:\n",
            "But now the king and part made is no livinges,\n",
            "And yet\n",
            "</answer>\n",
            "<input>\n",
            "First Citizen: What is the meaning of life?  Second Citizen:\n",
            "</input>\n",
            "<answer>\n",
            "\n",
            "Them thou art no people, I had he end to't, and\n",
            "conveyed the sus? I have your tale pardon;\n",
            "You'll acquaint him in the shame strue may field:\n",
            "Ae the g\n",
            "</answer>\n",
            "<input>\n",
            "KING: If a king is a grandfather does it mean he's the father too? QUEEN:\n",
            "</input>\n",
            "<answer>\n",
            "\n",
            "What on the night?\n",
            "\n",
            "RICHARD:\n",
            "I could have such from his life be my stale,\n",
            "Because I forward with his chair than he hours.\n",
            "\n",
            "GLOUCESTER:\n",
            "Hear me, my lo\n",
            "</answer>\n"
          ]
        }
      ],
      "source": [
        "while True:\n",
        "    message: str = input(\">: \")\n",
        "\n",
        "    if message == \"exit\":\n",
        "        break\n",
        "\n",
        "    # prompt: str  = f\"ROMEO:\\n{message}\\n\\nJULIET:\\n\"\n",
        "    response:str = generate(transformer, message, 150, 0.8)\n",
        "\n",
        "    # print(\"Juliet:\", response[len(prompt):])\n",
        "    print(f\"<input>\\n{message}\\n</input>\")\n",
        "    print(f\"<answer>\\n{response[len(message):]}\\n</answer>\")"
      ]
    }
  ],
  "metadata": {
    "accelerator": "GPU",
    "colab": {
      "gpuType": "T4",
      "provenance": []
    },
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "codemirror_mode": {
        "name": "ipython",
        "version": 3
      },
      "file_extension": ".py",
      "mimetype": "text/x-python",
      "name": "python",
      "nbconvert_exporter": "python",
      "pygments_lexer": "ipython3",
      "version": "3.14.9"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 5
}
