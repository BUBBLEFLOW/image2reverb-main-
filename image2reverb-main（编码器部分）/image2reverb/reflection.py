# ========================== image2reverb==========================
import numpy as np
import cv2
import torch
import os
# ===================== xRIR 推荐手机相机参数 =====================
def get_xrir_mobile_camera_params(img_size: int):
    """
    获取局部深度图的推荐相机内参（手机主摄近似）
    :param img_size: 输入深度图的宽高（假设方形）
    :return: K (3x3), dist (5,)
    """
    fov = 75.0  # 视场角，单位：度

    fx = fy = (img_size / 2.0) / np.tan(np.deg2rad(fov) / 2.0)
    cx = cy = img_size / 2.0

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float32)

    dist = np.array([-0.15, 0.08, 0.001, 0.001, -0.03], dtype=np.float32)

    return K, dist


# ===================== 深度图畸变矫正 =====================
def undistort_depth_map(depth_map: np.ndarray, K: np.ndarray, dist: np.ndarray):
    """
    对局部深度图进行畸变矫正
    :param depth_map: HxW 单通道深度图
    :param K: 相机内参
    :param dist: 畸变系数
    :return: 矫正后的深度图, 新内参
    """
    h, w = depth_map.shape
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0)
    depth_undistorted = cv2.undistort(depth_map, K, dist, None, new_K)
    return depth_undistorted, new_K


# ===================== 生成 I_coord =====================
def generate_Icoord_from_local_depth_maps(depth_maps: list, Ks: list, H=64, W=64):
    """
    将局部深度图转换为 I_coord (每个像素对应房间三维坐标)
    :param depth_maps: list of HxW np.ndarray
    :param Ks: list of 3x3 np.ndarray 内参
    :param H: 输出高度
    :param W: 输出宽度
    :return: I_coord HxWx3 np.ndarray
    """
    I_coord = np.zeros((H, W, 3), dtype=np.float32)

    depth = depth_maps[0]  # 取第一视角
    K = Ks[0]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    h, w = depth.shape

    for i in range(H):
        for j in range(W):
            u = int(j / W * w)
            v = int(i /H * h)
            d = depth[v, u]

            x = (u - cx) * d / fx
            y = (v - cy) * d / fy
            z = d

            I_coord[i, j] = [x, y, z]

    return I_coord


# ===================== 生成反射图及坐标 =====================
def generate_reflection_maps_from_tensor(depth_tensor: torch.Tensor, room_xyz: torch.Tensor, img_size=64):
    """
    将模型输入深度图 tensor 转成 I_coord 和 reflection maps
    :param depth_tensor: [B,1,H,W] torch.Tensor
    :param room_xyz: 输入的房间坐标，包含接收器和声源位置 (6,)
    :param img_size: 输出尺寸
    :return: Is_rf, Ir_rf, I_coord torch.Tensor [B,3,H,W]
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    B, C, H, W = depth_tensor.shape
    Is_list, Ir_list, Icoord_list = [], [], []

    # 提取接收器和声源坐标
    P_r = room_xyz[:, :3].to(device)  # 接收器位置
    P_s = room_xyz[:, 3:].to(device) # 声源位置
    z_w = torch.tensor([0., 0., 1.], device=device)

    # 相机参数
    K, dist = get_xrir_mobile_camera_params(H)
    # print(f"P_s shape : {P_s.shape}")

    for b in range(B):
        P_r_b = P_r[b]  # [3]
        P_s_b = P_s[b]  # [3]

        # 相机 z 轴：receiver -> source
        z_c = P_s_b - P_r_b
        z_c = z_c / torch.norm(z_c)

        # 相机 x 轴（使用 Z-up）
        x_c = torch.cross(z_w, z_c)
        x_c = x_c / torch.norm(x_c)

        # 相机 y 轴（右手系）
        y_c = torch.cross(z_c, x_c)

        # world -> camera rotation
        R_b = torch.stack([x_c, y_c, z_c], dim=1)  # [3,3]

        # source in camera frame（关键：坐标统一）
        P_s_cam = R_b @ (P_s_b - P_r_b)  # [3]

        # depth_np = depth_tensor[b, 0].cpu().numpy()  # HxW
        depth_tensor = depth_tensor.to(device)
        depth_np = depth_tensor[b, 0].cpu().detach().numpy()

        # 深度图畸变矫正
        depth_u, K_u = undistort_depth_map(depth_np, K, dist)

        # 生成 I_coord
        depth_maps = [depth_u]
        Ks = [K_u]
        I_coord = generate_Icoord_from_local_depth_maps(depth_maps, Ks, H=H, W=W)
        I_coord = torch.from_numpy(I_coord).float().to(device)
        I_coord = I_coord.permute(2, 0, 1)  # 变为 [1, 3, 224, 224]
        # I_coord = I_coord.expand(B, 3, 224, 224)  # 扩展为 [batch_size, 3, 224, 224]
        # print(I_coord.shape)


        # 生成 reflection maps
        Ir_rf = I_coord.clone()
        Is_rf = P_s_cam.view(3, 1, 1) - I_coord
        # Is_rf = P_s[b] - I_coord
        # print(f"Ir_rf shape: {Ir_rf.shape}")
        # print(f"Is_rf shape: {Is_rf.shape}")

        # 转为 torch.Tensor [3,H,W]
        Is_list.append(Is_rf)
        Ir_list.append(Ir_rf)
        Icoord_list.append(I_coord)

    # 堆叠成 batch
    Is_rf_batch = torch.stack(Is_list, dim=0)
    Ir_rf_batch = torch.stack(Ir_list, dim=0)
    I_coord_batch = torch.stack(Icoord_list, dim=0)
    # print(Is_rf_batch.shape)
    # print(Ir_rf_batch.shape)
    # print(I_coord_batch.shape)

    return Is_rf_batch, Ir_rf_batch, I_coord_batch



