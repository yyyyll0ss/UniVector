import torch.nn as nn
import torch
from util.misc import inverse_sigmoid


class CircConv(nn.Module):
    def __init__(self, state_dim, out_state_dim=None, n_adj=4):
        super(CircConv, self).__init__()

        self.n_adj = n_adj
        out_state_dim = state_dim if out_state_dim is None else out_state_dim
        self.fc = nn.Conv1d(state_dim, out_state_dim, kernel_size=self.n_adj*2+1)

    def forward(self, input):
        if self.n_adj != 0:
            input = torch.cat([input[..., -self.n_adj:], input, input[..., :self.n_adj]], dim=2)
        return self.fc(input)


class DilatedCircConv(nn.Module):
    def __init__(self, state_dim, out_state_dim=None, n_adj=4, dilation=1):
        super(DilatedCircConv, self).__init__()

        self.n_adj = n_adj
        self.dilation = dilation
        out_state_dim = state_dim if out_state_dim is None else out_state_dim
        self.fc = nn.Conv1d(state_dim, out_state_dim, kernel_size=self.n_adj*2+1, dilation=self.dilation)

    def forward(self, input):
        if self.n_adj != 0:
            input = torch.cat([input[..., -self.n_adj*self.dilation:], input, input[..., :self.n_adj*self.dilation]], dim=2)
        return self.fc(input)


class DilatedConv(nn.Module):
    def __init__(self, state_dim, out_state_dim=None, kernel_size=3, dilation=1):
        super(DilatedConv, self).__init__()

        self.dilation = dilation
        out_state_dim = state_dim if out_state_dim is None else out_state_dim
        self.fc = nn.Conv1d(state_dim, out_state_dim, kernel_size=kernel_size, dilation=self.dilation)

    def forward(self, input):
        return self.fc(input)


_conv_factory = {
    'grid': CircConv,
    'dgrid': DilatedCircConv,
    'dconv': DilatedConv
}

class BasicBlock(nn.Module):
    def __init__(self, state_dim, out_state_dim, conv_type, n_adj=4, dilation=1):
        super(BasicBlock, self).__init__()
        if conv_type == 'grid':
            self.conv = _conv_factory[conv_type](state_dim, out_state_dim, n_adj)
        else:
            self.conv = _conv_factory[conv_type](state_dim, out_state_dim, n_adj, dilation)
        self.relu = nn.ReLU(inplace=True)
        self.norm = nn.BatchNorm1d(out_state_dim)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.norm(x)
        return x


class Snake(nn.Module):
    def __init__(self, state_dim, feature_dim, conv_type='dgrid'):
        super(Snake, self).__init__()
        self.head = BasicBlock(feature_dim, state_dim, conv_type)
        self.res_layer_num = 7
        dilation = [1, 1, 1, 2, 2, 4, 4]
        n_adj = 4
        for i in range(self.res_layer_num):
            if dilation[i] == 0:
                conv_type = 'grid'
            else:
                conv_type = 'dgrid'
            conv = BasicBlock(state_dim, state_dim, conv_type, n_adj=n_adj, dilation=dilation[i])
            self.__setattr__('res'+str(i), conv)

        fusion_state_dim = 256
        
        self.fusion = nn.Conv1d(state_dim * (self.res_layer_num + 1), fusion_state_dim, 1)
        
        self.prediction = nn.Sequential(
            nn.Conv1d(state_dim * (self.res_layer_num + 1) + fusion_state_dim, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 64, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 2, 1)
        )

    def forward(self, x):
        states = []
        x = self.head(x)
        states.append(x)
        for i in range(self.res_layer_num):
            x = self.__getattr__('res'+str(i))(x) + x
            states.append(x)

        state = torch.cat(states, dim=1)
        
        global_state = torch.max(self.fusion(state), dim=2, keepdim=True)[0]
        global_state = global_state.expand(global_state.size(0), global_state.size(1), state.size(2))
        state = torch.cat([global_state, state], dim=1)
        
        x = self.prediction(state)

        return x

def img_poly_to_can_poly(img_poly):
    if len(img_poly) == 0:
        return torch.zeros_like(img_poly)
    x_min = torch.min(img_poly[..., 0], dim=-1)[0]
    y_min = torch.min(img_poly[..., 1], dim=-1)[0]
    can_poly = img_poly.clone()
    can_poly[..., 0] = can_poly[..., 0] - x_min[..., None]
    can_poly[..., 1] = can_poly[..., 1] - y_min[..., None]
    return can_poly

# def get_gcn_feature(cnn_feature, img_poly, ind=None):
#     img_poly = img_poly.clone()
#     img_poly[..., 0] = img_poly[..., 0] * 2 - 1
#     img_poly[..., 1] = img_poly[..., 1] * 2 - 1
#
#     if ind != None:
#         batch_size = cnn_feature.size(0)
#         gcn_feature = torch.zeros([img_poly.size(0), img_poly.size(1), cnn_feature.size(1)]).to(
#             img_poly.device)
#         for i in range(batch_size):
#             poly = img_poly[ind == i].unsqueeze(0)
#             feature = torch.nn.functional.grid_sample(cnn_feature[i:i+1], poly, align_corners=True)[0].permute(1, 2, 0)
#             gcn_feature[ind == i] = feature
#     else:
#         batch_size = img_poly.size(0)
#         gcn_feature = torch.zeros([img_poly.size(0), img_poly.size(1), img_poly.size(2), cnn_feature.size(1)]).to(
#             img_poly.device)
#         for i in range(batch_size):
#             poly = img_poly[i].unsqueeze(0)
#             feature = torch.nn.functional.grid_sample(cnn_feature[i:i+1], poly, align_corners=True)[0].permute(1, 2, 0)
#             gcn_feature[i] = feature
#     return gcn_feature

def get_gcn_feature(cnn_feature, img_poly):
    img_poly = img_poly.clone()
    img_poly[..., 0] = img_poly[..., 0] * 2 - 1
    img_poly[..., 1] = img_poly[..., 1] * 2 - 1

    batch_size = img_poly.size(0)
    gcn_feature = torch.zeros([img_poly.size(0), img_poly.size(1), img_poly.size(2), cnn_feature.size(1)]).to(
        img_poly.device)
    for i in range(batch_size):
        poly = img_poly[i].unsqueeze(0)
        feature = torch.nn.functional.grid_sample(cnn_feature[i:i+1], poly)[0].permute(1, 2, 0)
        gcn_feature[i] = feature
    return gcn_feature

def evolve_poly(snake, cnn_feature, i_it_poly, c_it_poly, ind=None, stride=1.):
    if len(i_it_poly) == 0:
        return torch.zeros_like(i_it_poly)
    if ind != None:
        init_feature = get_gcn_feature(cnn_feature, i_it_poly, ind)
        init_input = torch.cat([init_feature, c_it_poly], dim=-1)
        offset = snake(init_input.permute(0, 2, 1)).permute(0, 2, 1)
        i_poly = inverse_sigmoid(i_it_poly) + offset * stride
    else:
        init_feature = get_gcn_feature(cnn_feature, i_it_poly)
        b, q_n, n_p, d = init_feature.shape
        init_feature = init_feature.flatten(0, 1)
        c_it_poly = c_it_poly.flatten(0, 1)
        init_input = torch.cat([init_feature, c_it_poly], dim=-1)
        offset = snake(init_input.permute(0, 2, 1)).permute(0, 2, 1)
        offset = offset.reshape(b, q_n, n_p, 2)
        i_poly = inverse_sigmoid(i_it_poly) + offset * stride
    return i_poly

def init_control_points_from_anchor_all_side(reference_points_anchor, poly_length):
    # reference_points_anchor: nq, 4
    # return size:
    # - reference_points: (nq, n_pts, 2)
    assert reference_points_anchor.shape[-1] == 4
    reference_points = reference_points_anchor[:, None, :2].repeat(1, poly_length, 1)

    cx, cy, w, h = reference_points_anchor.split(1, dim=-1)
    pts_per_side = poly_length // 4

    # 填充左边
    x_left = cx - w / 2
    y_left = cy - h / 2 + torch.linspace(0, 1, pts_per_side, device=reference_points_anchor.device) * h
    reference_points[:, :pts_per_side, 0] = x_left
    reference_points[:, :pts_per_side, 1] = y_left

    # 填充顶边
    x_top = cx - w / 2 + torch.linspace(0, 1, pts_per_side, device=reference_points_anchor.device) * w
    y_top = cy + h / 2
    reference_points[:, pts_per_side:2 * pts_per_side, 0] = x_top
    reference_points[:, pts_per_side:2 * pts_per_side, 1] = y_top

    # 填充右边
    x_right = cx + w / 2
    y_right = cy + h / 2 - torch.linspace(0, 1, pts_per_side, device=reference_points_anchor.device) * h
    reference_points[:, 2 * pts_per_side:3 * pts_per_side, 0] = x_right
    reference_points[:, 2 * pts_per_side:3 * pts_per_side, 1] = y_right

    # 填充底边
    x_bottom = cx + w / 2 - torch.linspace(0, 1, pts_per_side, device=reference_points_anchor.device) * w
    y_bottom = cy - h / 2
    reference_points[:, 3 * pts_per_side:, 0] = x_bottom
    reference_points[:, 3 * pts_per_side:, 1] = y_bottom

    reference_points = torch.clamp(reference_points, 0, 1)
    return reference_points

def add_noise_and_smooth(polygons, noise_std=0.5, smooth_factor=0.1, length=50):
    """
    对输入的多边形坐标添加噪声，并对多边形进行平滑处理。

    参数:
    - polygons: (n, 80) 的张量，表示 n 个长度为 40 的多边形
    - noise_std: 噪声的标准差
    - smooth_factor: 平滑因子

    返回:
    - (n, 80) 的张量，表示添加了噪声并平滑后的多边形
    """
    n, num_points = polygons.shape
    assert num_points % 2 == 0, "输入的多边形坐标长度必须是偶数"

    # 生成噪声
    noise = torch.normal(mean=0.0, std=noise_std, size=(n, num_points), dtype=polygons.dtype, device=polygons.device)

    # 添加噪声
    noisy_polygons = polygons + noise

    # # 将每个多边形的点数分成 x 和 y 坐标
    # x_coords = noisy_polygons[:, :num_points]
    # y_coords = noisy_polygons[:, num_points:]
    #
    # # 平滑处理
    # def smooth_coords(coords, factor):
    #     smooth_coords = coords.clone()
    #     for i in range(1, coords.size(1) - 1):
    #         smooth_coords[:, i] = (1 - factor) * coords[:, i] + factor * (coords[:, i - 1] + coords[:, i + 1]) / 2
    #     return smooth_coords
    #
    # smoothed_x = smooth_coords(x_coords, smooth_factor)
    # smoothed_y = smooth_coords(y_coords, smooth_factor)
    #
    # smoothed_polygons = torch.cat((smoothed_x, smoothed_y), dim=1)

    return noisy_polygons   # smoothed_polygons
