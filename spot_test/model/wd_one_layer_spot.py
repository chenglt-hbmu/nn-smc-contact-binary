import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class WDOneLayer(nn.Module):
    """
    WDOneLayer neural network with skip connections.

    Architecture:
    - Input layer: 9 parameters
    - Hidden layers: [500, 500, 500, 500]
    - Output layer: 101 light curve points
    - Skip connection: Input concatenated to last hidden layer
    """

    def __init__(self, input_size, hidden_sizes, output_size):
        super(WDOneLayer, self).__init__()
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.layers = nn.ModuleList()
        self.current_size = input_size

        for idx in range(len(hidden_sizes) - 1):
            self.layers.append(nn.Linear(self.current_size, hidden_sizes[idx]))
            self.layers.append(nn.ReLU())
            self.current_size = hidden_sizes[idx]

        if len(hidden_sizes) == 1:
            self.layers.append(nn.Linear(self.current_size, output_size))

        self.last2_fc = nn.Linear(self.current_size, self.hidden_sizes[-1])
        self.wd_fc = nn.Linear(self.input_size, self.hidden_sizes[-1])
        self.last1_fc_concat = nn.Linear(self.hidden_sizes[-1] * 2, output_size)

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer(out)

        if len(self.hidden_sizes) > 1:
            identity = F.relu(self.wd_fc(x))
            out = F.relu(self.last2_fc(out))
            out = torch.cat((out, identity), dim=1)
            out = self.last1_fc_concat(out)

        return out


class ScaledModel(nn.Module):
    def __init__(self, model, para_mean, para_std, curve_mean, curve_std,
                 stellar_input_dim, device=None):
        super().__init__()
        self.model = model
        self.stellar_input_dim = stellar_input_dim

        self.register_buffer('para_mean',
                             torch.tensor(np.array(para_mean, dtype=np.float32)))
        self.register_buffer('para_std',
                             torch.tensor(np.array(para_std, dtype=np.float32)))
        self.register_buffer('curve_mean',
                             torch.tensor(np.array(curve_mean, dtype=np.float32)))
        self.register_buffer('curve_std',
                             torch.tensor(np.array(curve_std, dtype=np.float32)))

        if device is not None:
            self.to(device)

    @property
    def input_dim(self) -> int:
        return self.stellar_input_dim

    @property
    def output_dim(self) -> int:
        return self.model.output_size

    @property
    def device(self):
        return getattr(self.model, 'device', torch.device('cpu'))

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        params = params.to(self.device)
        if params.shape[-1] >= self.stellar_input_dim:
            star = params[:, :self.stellar_input_dim]
        else:
            star = params
        norm = (star - self.para_mean) / self.para_std
        raw = self.model(norm)
        return raw * self.curve_std + self.curve_mean

    def predict(self, params):
        if isinstance(params, np.ndarray):
            params = torch.from_numpy(params).float().to(self.device)
        with torch.no_grad():
            return self.forward(params).cpu().numpy()


MODEL_SIGMA_MAG = 0.0  # model-error placeholder in magnitudes (zero for the demonstration checkpoint)


def load_model(model_path, device=None):
    if device is None or device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    model = WDOneLayer(
        input_size=checkpoint["input_size"],
        hidden_sizes=checkpoint["hidden_sizes"],
        output_size=checkpoint["output_size"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    model.device = device

    stellar_input_dim = checkpoint.get("input_size", checkpoint.get("input_dim", 9))

    para_mean = np.array(checkpoint["scaler_x_mean"])[:stellar_input_dim]
    para_std = np.array(checkpoint["scaler_x_scale"])[:stellar_input_dim]
    curve_mean = np.array(checkpoint["scaler_y_mean"])
    curve_std = np.array(checkpoint["scaler_y_scale"])

    scaled_model = ScaledModel(
        model=model,
        para_mean=para_mean,
        para_std=para_std,
        curve_mean=curve_mean,
        curve_std=curve_std,
        stellar_input_dim=stellar_input_dim,
        device=device,
    )

    phase_arr = checkpoint.get("phases", np.linspace(0, 1, 101))

    return phase_arr, scaled_model, MODEL_SIGMA_MAG
