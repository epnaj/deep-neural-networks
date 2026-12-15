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
      "execution_count": 31,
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
        "# embedder    = Embedder(tokenized_text, MODEL_D)\n",
        "# transformer = Transformer(HEADS, FF_WIDTH, DROPOUT_P, embedder, CONTEXT_WINDOW)\n",
        "\n",
        "# my smaller parameters\n",
        "embedder    = Embedder(tokenized_text, 256)\n",
        "transformer = Transformer(HEADS, 1024, DROPOUT_P, embedder, CONTEXT_WINDOW)"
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
      "execution_count": 32,
      "id": "NKlJW6_pM4v8",
      "metadata": {
        "id": "NKlJW6_pM4v8"
      },
      "outputs": [
        {
          "name": "stdout",
          "output_type": "stream",
          "text": [
            "my_smaller_20 | Epoch 1 | Train loss 2.5996, accuracy 26.71% | Val loss 2.3277, accuracy 31.25%\n",
            "my_smaller_20 | Epoch 2 | Train loss 2.2006, accuracy 35.20% | Val loss 2.1077, accuracy 37.57%\n",
            "my_smaller_20 | Epoch 3 | Train loss 2.0261, accuracy 40.27% | Val loss 1.9855, accuracy 40.84%\n",
            "my_smaller_20 | Epoch 4 | Train loss 1.9060, accuracy 43.49% | Val loss 1.8953, accuracy 43.49%\n",
            "my_smaller_20 | Epoch 5 | Train loss 1.8184, accuracy 45.85% | Val loss 1.8332, accuracy 45.20%\n",
            "my_smaller_20 | Epoch 6 | Train loss 1.7514, accuracy 47.66% | Val loss 1.7736, accuracy 46.82%\n",
            "my_smaller_20 | Epoch 7 | Train loss 1.6971, accuracy 49.03% | Val loss 1.7333, accuracy 48.20%\n",
            "my_smaller_20 | Epoch 8 | Train loss 1.6537, accuracy 50.15% | Val loss 1.7083, accuracy 48.92%\n",
            "my_smaller_20 | Epoch 9 | Train loss 1.6161, accuracy 51.13% | Val loss 1.6780, accuracy 49.61%\n",
            "my_smaller_20 | Epoch 10 | Train loss 1.5852, accuracy 51.93% | Val loss 1.6517, accuracy 50.55%\n",
            "my_smaller_20 | Epoch 11 | Train loss 1.5575, accuracy 52.62% | Val loss 1.6506, accuracy 50.72%\n",
            "my_smaller_20 | Epoch 12 | Train loss 1.5329, accuracy 53.29% | Val loss 1.6180, accuracy 51.60%\n",
            "my_smaller_20 | Epoch 13 | Train loss 1.5110, accuracy 53.79% | Val loss 1.6149, accuracy 51.66%\n",
            "my_smaller_20 | Epoch 14 | Train loss 1.4920, accuracy 54.28% | Val loss 1.6019, accuracy 52.15%\n",
            "my_smaller_20 | Epoch 15 | Train loss 1.4738, accuracy 54.75% | Val loss 1.5913, accuracy 52.51%\n",
            "my_smaller_20 | Epoch 16 | Train loss 1.4576, accuracy 55.12% | Val loss 1.5801, accuracy 52.82%\n",
            "my_smaller_20 | Epoch 17 | Train loss 1.4424, accuracy 55.57% | Val loss 1.5770, accuracy 52.97%\n",
            "my_smaller_20 | Epoch 18 | Train loss 1.4269, accuracy 55.96% | Val loss 1.5685, accuracy 53.09%\n",
            "my_smaller_20 | Epoch 19 | Train loss 1.4132, accuracy 56.30% | Val loss 1.5635, accuracy 53.39%\n",
            "my_smaller_20 | Epoch 20 | Train loss 1.3998, accuracy 56.68% | Val loss 1.5607, accuracy 53.64%\n"
          ]
        }
      ],
      "source": [
        "run_training(transformer, name=\"my_smaller_20\", epochs=20)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 33,
      "id": "d9o84mxqNMk0",
      "metadata": {
        "id": "d9o84mxqNMk0"
      },
      "outputs": [
        {
          "data": {
            "image/png": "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Dw83DBkyxODu7m547LHHLLY5duyY4aGHHlLbyH6599572+352gPOpazjXOr4OJeyjnOpWpxLNYxzKds4l+r8cym7CUzJlxv5srhmzRr1c2xsrMHHx8fwzjvvGOxdcnKyYc6cOYby8nL1c2VlpeGqq65SQRgyGP7++2+DXq83fPvtt6bdsXTpUsP+/fvtfvfcfffdKsiSlpam9kVmZqb68vzyyy/b3b75559/DB988IEhPz/fEBISYjUw9corrxji4uJMPy9evNig0+kMy5YtM3R18g9u7969hkcffbTBwNTy5csN9mb27NmGRYsWGXbv3m0zMCUTiUsvvVR9PosDBw6oicNHH31k6MrkPbVjxw7Tz+vWrVMHlr766ivTZdu2bTO8+uqr6vNn5MiRDEy1Is6lbONcqmGcS9nGuVQtzqUaxrmUbZxLdf65lN0EpuRo9KRJkywuu+WWW1T0kOr78MMP1Zee6upqu98948aNU68fqk+yDx944AGLy5544glDz5497Xp32QpMWRMREWF47rnnDPbieIGp7777zrB582ZDVlaWwd7s27fPZmBKMqVmzZplcZkEhZ9//nmDvRk7dqzh1ltvtXodA1Oti3OppuFcqhbnUrZxLmUd51K2cS5lG+dSnXcupbentbgjR460uGzMmDHYvXs3Kioq2u15dSRSP2nlypX44osvMGvWLLzwwgvQ6XSwZ1IHaMOGDbjggguQn5+PLVu2IC0trb2fVofh7++v1iubk5+lDk5OTk67Pa/OtA5eXk9SR4k099xzD2688Ua1tv2yyy5TtWwIePHFF/HBBx/gq6++wtKlS9V+cnV1xS233GJ3dUf279/P90w74Vzq+DiXqo9zqYZxLnViOJeqj3Mp6ziX6thzKbspfp6dnY2AgACLy+TnqqoqFXCoe509+uabb/Dvv//i0KFD6N+/vwrG2Lv09HRVcFgCUk899ZT6snzw4EGcfvrp+O677+Dr6wt7du+992LatGmIiYnBKaecooJ4v/32m+k95+fn195PsUMXgL3hhhvQt29fFYCxdxIE/+yzz1RQSs5LMf1zzjkHM2bMwMKFC2HvJk6cqPbDo48+qj6HpEj6M888o87bk9tvv10F5G6++eb2fip2iXOp4+Ncqj7OpRrGuVTzcS5liXOphnEu1bHnUnaTMeXk5KSqzJsrKSlRp87Ozu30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NM+oIiIiIuqIOJcioo6AGVNE1GXl5uZa/Cz1ouSywMBA9bOcZmdnW2wjP0unP2P9KAl8ZWVlteGzJiIiIuoYOJciorbAwBQRdenJlBQ2N/r9999VEfTRo0ern6WelCwBlMuMfvzxR7VUz9h179xzz1VL+8rLy03bFBUVobi4uE1/FyIiIqK2xrkUEbUFLuUjoi5TsFOceeaZCAkJUec9PDxUfSipGyXBp1mzZqnzkZGR6vonn3xSBaImT56MSy+9VBU1X7x4sUUwS4qY//nnnypYdf3116uufN9//70KctV9bCIiIqLOhHMpIuoIGJgiok4nIiIC06ZNw99//13vukGDBpkCU7KdBJ6kyHlKSgrefPNNFVwyCg4OVh35pDvf6tWrERoaiq1bt6Jfv36mbWS53+bNm/H5559j27ZtCA8Px4IFC1T9KtG3b1+cf/75Fs9B7keeHxEREVFHxLkUEXUkOoMUXSEi6mLef/99NWJjY9v7qRARERF1OpxLEVFbYY0pIiIiIiIiIiJqFwxMEVGXZG2JHRERERFxLkVEHQuX8hERERERERERUbtgxhQREREREREREbULBqaIiIiIiIiIiKhdMDBFRERERERERETtgoEpIiIiIiIiIiJqFwxMERERERERERFRu2BgioiIiIiIiIiI2gUDU0RERERERERE1C4YmCIiIiIiIiIionbBwBQREREREREREaE9/D9xT8MwY5ldRgAAAABJRU5ErkJggg==",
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
      "execution_count": 34,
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
      "execution_count": 35,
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
      "execution_count": 36,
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
            "Our wife the now of our wife.\n",
            "\n",
            "SICINIUS:\n",
            "To grief all of you,\n",
            "Lalour leave brake\n",
            "Hath would drim in the ranth.\n",
            "\n",
            "BUCKINGHAM:\n",
            "My MARGARET:\n",
            "What is fare\n",
            "</answer>\n",
            "<input>\n",
            "KING RICHARD III: My kingdom falls, my soldiers flee, And all my friends have turned against me.  QUEEN ELIZABETH:\n",
            "</input>\n",
            "<answer>\n",
            "\n",
            "Let me so fear and dead in my rost,\n",
            "And I did I his have undog the cast and my from\n",
            "By that doth heart the to the unto their cain\n",
            "And many good relie\n",
            "</answer>\n",
            "<input>\n",
            "ROMEO: What dost thou think of artificial intelligence?  JULIET:\n",
            "</input>\n",
            "<answer>\n",
            "\n",
            "How! come you sing, and a stir?\n",
            "\n",
            "MENENIUS:\n",
            "I have heard could u for his body?\n",
            "\n",
            "LADY CAPULET:\n",
            "O my lord, and soul can his cause:\n",
            "\n",
            "LEONTES:\n",
            "I see think\n",
            "</answer>\n",
            "<input>\n",
            "First Citizen: What is the meaning of life?  Second Citizen:\n",
            "</input>\n",
            "<answer>\n",
            "\n",
            "So, go that win the like in an and tent.\n",
            "\n",
            "QUEEN MARGARET:\n",
            "I dre the cause of it fall the me.\n",
            "\n",
            "KING RICHARD II:\n",
            "Yet be have not King Richard.\n",
            "\n",
            "KING RI\n",
            "</answer>\n",
            "<input>\n",
            "KING: If a king is a grandfather does it mean he's the father too? QUEEN:\n",
            "</input>\n",
            "<answer>\n",
            "\n",
            "Where he slay you to heaven.\n",
            "\n",
            "KING HENRY VI:\n",
            "Thou deserve your soul their made pity thee,\n",
            "I shall not do see me no so cape.\n",
            "\n",
            "DUCESTER:\n",
            "Ay, do no, by \n",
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
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "id": "71f03bd6",
      "metadata": {},
      "outputs": [],
      "source": []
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
