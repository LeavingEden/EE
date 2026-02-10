import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from init_data import RU_array, PN_array, User_array
matplotlib.rcParams['font.family'] = 'SimHei'
ON = 1
OFF = 0
# 前提，我们假设有5个RU，4个PN，包含PN0，0-10个用户，每次模拟时用户数量和位置确定,
# 每个Rk连接5-10个用户
'''
数据结构
RU_array: id 编号  sta 激活状态  pos 地理位置  Km 用户-RU关系  Pm RU功耗
PN_array: id 编号  sta 激活状态  pos 地理位置  Jm RU-PN关系 
          Kj 用户-PN关系  C_ai AI计算单元  C_bbu BBU计算单元  C_max 总计算单元  Pj PN功耗
User_array: id 编号  pos 地理位置  dis 到RU距离（m） Tr 下行延迟  Tp 处理延迟  Tw 传世延迟
'''

def Get_pos(cen_x: float, cen_y: float, length: float):
    x_list = [0,0,0,0,0,0]
    y_list = [0,0,0,0,0,0]
    x_list[0] = cen_x + length
    x_list[1] = cen_x + length / 2
    x_list[2] = cen_x - length / 2
    x_list[3] = cen_x - length
    x_list[4] = x_list[2]
    x_list[5] = x_list[1]
    y_list[0] = cen_y
    y_list[1] = cen_y + length / 2 * 1.73
    y_list[2] = y_list[1]
    y_list[3] = y_list[0]
    y_list[4] = cen_y - length / 2 * 1.73
    y_list[5] = y_list[4]
    pos = [(x,y) for x,y in zip(x_list,y_list)]
    return pos

def Random_pos(
        x_min: int, x_max: int, y_min: int, y_max: int,
        num_points: int, density: float = 0.01,
        max_points: int = 5000
):
    """
    在整数矩形范围内按泊松点分布生成整数坐标

    参数：
        x_min/x_max: x轴整数范围（左/右边界，需x_min < x_max且均为整数）
        y_min/y_max: y轴整数范围（下/上边界，需y_min < y_max且均为整数）
        density: 泊松点密度（单位面积内的平均点数，如0.01→每100单位面积1个点）
        max_points: 最大生成点数（避免密度过高导致内存溢出，默认1000）

    返回：
        points: 按泊松点分布生成的**整数坐标列表**（格式：[(x1,y1), (x2,y2), ...]）
    """
    # 1. 参数校验
    if num_points < 0:
        raise ValueError("点数量不能为负数")
    if num_points > max_points:
        raise ValueError(f"点数量{num_points}超过最大限制{max_points}")

    # 2. 计算矩形范围（处理闭区间，randint左闭右开→x_max+1包含x_max）
    width = x_max - x_min
    height = y_max - y_min
    if width <= 0 or height <= 0:
        raise ValueError("矩形范围无效（x_min需<x_max，y_min需<y_max）")

    # 3. 生成固定数量的整数坐标（均匀分布，保证空间随机性）
    # 注：randint(low, high)→low≤x<high，故x_max+1可包含x_max
    x_coords = np.random.randint(low=x_min, high=x_max + 1, size=num_points).tolist()
    y_coords = np.random.randint(low=y_min, high=y_max + 1, size=num_points).tolist()

    # 4. 组合为坐标对
    points = list(zip(x_coords, y_coords))
    print(x_coords,'\n')
    print(points,'\n')
    return points
    return points

def RU_to_PN(ru_array: list, pn_array: list) -> list:
    """
    将每个RU分配到最近的PN（不论PN是否激活），并将RU编号存入PN的Jm数组

    参数：
        ru_array: RU数组，格式：[{"id": 1, "pos": (x1,y1)}, {"id": 2, "pos": (x2,y2)}, ...]
        pn_array: PN数组，格式：[{"id": 1, "pos": (a1,b1), "Jm": []}, ...]（需预先初始化Jm为[]）

    返回：
        pn_array: 更新后的PN数组（每个PN的Jm数组包含最近RU的编号）
    """
    # 1. 清空所有PN的Jm数组（避免历史数据）
    for pn in pn_array:
        pn["Jm"].clear()  # 清空数组

    # 2. 遍历每个RU，计算与所有PN的距离，找到最近的PN
    for ru in ru_array:
        # 获取RU的编号和位置
        ru_id = ru["id"]
        ru_x, ru_y = ru["pos"]
        # RU休眠直接跳过
        if ru.get("sta", OFF) != 1:
            #print("tiaoguo", '\n')
            continue  # 跳过休眠RU
        # 初始化最小距离和最近PN
        min_distance = float("inf")  # 初始为无穷大
        nearest_pn = None

        # 遍历所有PN，计算距离
        for pn in pn_array:
            pn_id = pn["id"]
            pn_x, pn_y = pn["pos"]

            # 计算欧氏距离（通信场景常用，若需曼哈顿距离可替换为abs(ru_x-pn_x)+abs(ru_y-pn_y)）
            distance = math.hypot(ru_x - pn_x, ru_y - pn_y)  # 等价于sqrt((x1-x2)²+(y1-y2)²)

            # 更新最小距离和最近PN（严格小于才更新，确保唯一最近PN；若需处理相等距离见扩展）
            if distance < min_distance:
                min_distance = distance
                nearest_pn = pn

        # 3. 将RU编号加入最近PN的Jm数组
        if nearest_pn is not None:
            nearest_pn["Jm"].append(ru_id)  # 数组允许重复，按遍历顺序添加

    return pn_array

def User_to_RU(user_array: list, ru_array: list) -> tuple[list, list]:
    """
    将每个User分配到最近的激活RU，并将User编号存入RU的Km数组，同时记录距离到User的dis字段

    参数：
        user_array: User数组，格式：[{"id": 1, "pos": (x1,y1), "dis": None}, ...]（需预先初始化dis为None）
        ru_array: RU数组，格式：[{"id": 1, "pos": (a1,b1), "status": 1, "Km": []}, ...]（需预先初始化Km为[]，status=1/0）

    返回：
        tuple: (更新后的user_array, 更新后的ru_array)
    """
    # 1. 清空所有RU的Km数组（避免历史数据）
    for ru in ru_array:
        ru["Km"].clear()  # 清空数组

    # 2. 初始化所有User的dis为None（避免历史数据）
    for user in user_array:
        user["dis"] = None  # 重置距离

    # 3. 遍历每个User，计算与所有激活RU的距离，找到最近的激活RU
    for user in user_array:
        # 获取User的编号和位置（跳过User_array[0]的默认值，id=0）
        if user["id"] == 0:
            continue  # 跳过默认值

        user_id = user["id"]
        user_x, user_y = user["pos"]

        # 初始化最小距离和最近激活RU
        min_distance = float("inf")  # 初始为无穷大
        nearest_active_ru = None

        # 遍历所有RU，仅处理激活的RU（status=1）
        for ru in ru_array:
            # 仅考虑激活的RU（status=1）
            if ru.get("sta", OFF) != 1:
                #print("tiaoguo",'\n')
                continue  # 跳过休眠RU

            # 获取激活RU的编号和位置
            ru_id = ru["id"]
            ru_x, ru_y = ru["pos"]

            # 计算User到激活RU的欧氏距离
            distance = math.hypot(user_x - ru_x, user_y - ru_y)

            # 更新最小距离和最近激活RU
            if distance < min_distance:
                min_distance = distance
                nearest_active_ru = ru

        # 4. 将User编号加入最近激活RU的Km数组，并记录距离到User的dis字段
        if nearest_active_ru is not None:
            # 加入RU的Km数组
            nearest_active_ru["Km"].append(user_id)
            # 记录距离到User的dis字段
            user["dis"] = round(min_distance, 1)  # 存储最短距离

    return user_array, ru_array

# 以下是参考数据单位分别是Hz、W
B_J0 = 5e6
B_J = 1e6
P_k = 0.1
Alpha = 3
H_k = 1e-6
I_k = 1e-14
Sigma2 = 4e-15
tau = 20
D = 2000

def User_to_PN(user_array: list, ru_array: list, pn_array:list):
    # 1. 清空所有PN的Kj数组（避免历史数据）
    for pn in pn_array:
        pn["Kj"].clear()

    # 2. 将RU的用户数组放入PN中
    for pn in pn_array:
        for ru in pn["Jm"]:
            if pn.get("sta", OFF) != 1:
                pn0 = next((p for p in pn_array if p["id"] == 0), None)
                pn0["Kj"] = list(set(pn0["Kj"]).union(ru_array[ru]["Km"]))
            else:
                pn["Kj"] = list(set(pn["Kj"]).union(ru_array[ru]["Km"]))
    for pn in pn_array:
        if pn["Kj"] != [] and pn["id"] != 0:
            bk = B_J / len(pn["Kj"])
            for uid in pn["Kj"]:
                user = next((user for user in user_array if user["id"] == uid), None)
                user["Bk"] = round(bk,1)
        if pn["Kj"] != [] and pn["id"] == 0:
            bk0 = B_J0 / len(pn["Kj"])
            for uid in pn["Kj"]:
                user = next((user for user in user_array if user["id"] == uid), None)
                user["Bk"] = round(bk0,1)
    return user_array,pn_array


# 计算这些数值，尝试先不引入Transformer，先用DRL解决少量数据
# 计算得到的时间都是以ms为单位
# 下行时延
def T_tr(user:list ,d:float=1000 ,pk:float = 0.1, alpha: float = 3, hk: float = 1e-6, ik: float = 1e-14, sigma2: float = 1e-15) :
    # 利用公式（1）
    rk_max = 2e5
    bk = user["Bk"]
    dis = user["dis"]
    loss = dis ** (-alpha)
    received_power = pk * hk * loss
    sinr = received_power / (ik + sigma2)
    rk = round(bk * float(np.log2(1 + sinr)),1)
    if rk > rk_max:
        rk = rk_max
    tr = round(d / rk * 1000,2)
    return rk, tr
# 处理时延
def T_process(user:list, pn_array:list) :
    bj = 0
    c_ai = 0
    for pn in pn_array:
        if user["id"] in pn["Kj"]:
            bj = len(pn["Kj"])
            c_ai = pn["C_ai"]
            break
        else:
            bj = 0

    alpha_tp = 0.3051
    l0 = 1.0524
    if c_ai != 0:
        tp = round(float(alpha_tp * bj / c_ai) + l0, 2)
    else:
        tp = 1000
    return tp

def T_wired():
    return 10

def P_m(ru:list, pk:float = 0.1):
    eta_pa = 0.45
    p_fix = 0.5
    p_sleep = 0.2
    user_num = len(ru["Km"])
    if user_num == 0:
        pm = p_sleep
    else:
        pm = p_fix + user_num * pk / eta_pa
    return round(pm,2)
# 大概平均每个计算单元2w
def P_j(pn:list, user_array:list, d:float=1000):
    # BBU部分
    esp_bbu = 3e-13
    sum_rk = 0
    FBBU = 10
    gam = 0.8
    for uid in pn["Kj"]:
        user = next((u for u in user_array if u["id"] == uid), None)
        if user and user["Rk"] is None:
            sum_rk += user["Rk"]

    if pn["C_bbu"] != 0:
        f_bbu = sum_rk * FBBU / pn["C_bbu"] / gam
    else:
        f_bbu = 0
    p_bbu = esp_bbu * f_bbu * f_bbu
    # AI部分
    esp_ai = 3e-13
    sum_u = len(pn["Kj"])
    FPS = 30
    FAI = 10
    if pn["C_ai"] != 0:
        f_ai = sum_u * FAI * d * FPS / pn["C_ai"] / gam
    else:
        f_ai = 0
    p_ai = esp_ai * f_ai * f_ai
    # 总功耗
    pj_bbu_sta = 0.8
    pj_ai_sta = 0.8
    pj_sta = 20
    pj_sleep = 10
    pj_active = pn["C_ai"] * (p_ai + pj_ai_sta) + pn["C_bbu"] * (p_bbu + pj_bbu_sta) + pj_sta
    if pn["sta"] != 0:
        return round(pj_active,2)
    else:
        return pj_sleep

def EE(user_array:list, ru_array:list , pn_array:list, tau:float = 20, fps:float = 30, t_min = 50):
    sum_user = 0
    for user in user_array:
        if user["id"] == 0:
            continue
        sum_t = user["Tr"] + user["Tp"] + user["Tw"]
        if sum_t < t_min:
            sum_user += 1
    sum_pm = 0
    for ru in ru_array:
        if ru["id"] == 0:
            continue
        sum_pm += ru["Pm"]
    sum_pj = 0
    for pn in pn_array:
        sum_pj += pn["Pj"]
    ee = 0
    if sum_pj + sum_pm > 0:
        ee = tau * fps * sum_user / sum_pm / sum_pj
    return ee

def pos_show(
        user_array: list,  # User数组（格式：[{"id":0,"pos":(0,0)}, {"id":1,"pos":(x1,y1)}, ...]）
        ru_array: list,  # RU数组（格式：[{"id":1,"pos":(x1,y1)}, ...]）
        pn_array: list,  # PN数组（格式：[{"id":1,"pos":(x1,y1)}, ...]）
        x_min: int = 0,  # x轴最小值（需与坐标范围一致）
        x_max: int = 1450,  # x轴最大值
        y_min: int = 0,  # y轴最小值
        y_max: int = 1250,  # y轴最大值
        ru_color: str = 'black',  # RU颜色（默认黑）
        pn_color: str = 'red',  # PN颜色（默认红）
        user_color: str = 'blue',  # User颜色（默认蓝）
        point_size: int = 50,  # 点大小（默认50，可调整）
        show_legend: bool = True,  # 是否显示图例（默认是）
        title: str = "RU/PN/User位置可视化"  # 图标题
) -> None:
    """
    在图片上显示RU、PN、User的位置（分别用黑、红、蓝表示）

    参数：
        ru_array: RU数组，每个元素含"id"和"pos"（如[{"id":1,"pos":(100,200)}, ...]）
        pn_array: PN数组，格式同RU
        user_array: User数组，格式同RU（User_array[0]为默认值，会跳过）
        x_min/x_max: 画布的x轴范围（需与坐标范围一致）
        y_min/y_max: 画布的y轴范围（需与坐标范围一致）
        ru_color/pn_color/user_color: 各类型点的颜色（支持英文名称或十六进制）
        point_size: 点的大小（数值越大点越大）
        show_legend: 是否显示图例（默认显示）
        title: 图标题（默认"RU/PN/User位置可视化"）
    """
    # 1. 创建画布和坐标轴
    plt.figure(figsize=(10, 8))  # 画布大小（宽10，高8，可根据需求调整）
    ax = plt.gca()  # 获取当前坐标轴

    # 2. 提取各类型点的坐标（跳过User_array[0]的默认值）
    # RU坐标：从ru_array中提取"pos"
    ru_positions = [ru["pos"] for ru in ru_array if "pos" in ru and ru["pos"] != (0, 0)]
    # PN坐标：从pn_array中提取"pos"
    pn_positions = [pn["pos"] for pn in pn_array if "pos" in pn and pn["pos"] != (0, 0)]
    # User坐标：从user_array中提取"pos"，跳过User_array[0]（id=0的默认值）
    user_positions = [user["pos"] for user in user_array if user["id"] != 0 and "pos" in user]
    print("user_num",len(user_array))
    print("user_pos_num",len(ru_positions))
    # 3. 绘制各类型点（用scatter函数，支持颜色和大小设置）
    # 绘制RU（黑色）
    if ru_positions:
        ru_x, ru_y = zip(*ru_positions)  # 分离x、y坐标（如[(x1,y1),(x2,y2)]→(x1,x2),(y1,y2)）
        ax.scatter(ru_x, ru_y, c=ru_color, s=point_size, label="RU", edgecolor="white", linewidth=1)
    # 绘制PN（红色）
    if pn_positions:
        pn_x, pn_y = zip(*pn_positions)
        ax.scatter(pn_x, pn_y, c=pn_color, s=point_size * 1.5, label="PN", edgecolor="white", linewidth=1)  # PN点稍大
    # 绘制User（蓝色）
    if user_positions:
        user_x, user_y = zip(*user_positions)
        ax.scatter(user_x, user_y, c=user_color, s=point_size * 0.5, label="User", edgecolor="white",
                   linewidth=1)  # User点稍小

    # 4. 设置坐标轴范围和标签
    ax.set_xlim(x_min, x_max)  # x轴范围
    ax.set_ylim(y_min, y_max)  # y轴范围
    ax.set_xlabel("X坐标（m）", fontsize=12)  # x轴标签
    ax.set_ylabel("Y坐标（m）", fontsize=12)  # y轴标签
    ax.set_title(title, fontsize=14, fontweight="bold")  # 图标题

    # 5. 添加图例和网格（可选，提升可读性）
    if show_legend:
        ax.legend(loc="upper right", fontsize=10)  # 图例位置（右上）
    ax.grid(True, linestyle="--", alpha=0.7)  # 网格线（虚线，透明度0.7）

    # 6. 显示或保存图片
    plt.tight_layout()  # 自动调整布局，避免标签重叠
    plt.show()  # 显示图片（若需保存，替换为plt.savefig("positions.png", dpi=300)）
    # plt.savefig("positions.png", dpi=300, bbox_inches="tight")  # 保存为PNG（dpi=300高清）

# 主函数
# 根据PN生成RU坐标
'''
test_array = [{"id":0, "sta":OFF, "pos":(0,0), "Km":[], "Pm":None}]
test_num = 1
test_pos = []
for pn in PN_array:
    if pn["id"] == 0:
        continue
    pos = Get_pos(pn["pos"][0], pn["pos"][1], 200)
    for p in pos:
        if p not in test_pos:
            test_pos.append(p)
            test_array.append({
                "id":test_num,
                "sta":ON,
                "pos":p,
                "Km":[],
                "Pm":None
            })
            test_num += 1
for t in test_array:
    print(t,',')
'''

# 随机用户位置
'''
user_pos = Random_pos(0,1400,0,1200, 150)
for point_id, pos in enumerate(user_pos, start=1):  # start=1→id从1开始
    User_array.append({
        "id": point_id,
        "pos": pos,
        "dis":None,
        "Tr":0,
        "Tp":0,
        "Tw":0,
        "Bk":0,
        "Rk":0
    })

for u in User_array:
    print(u,',')
for pn in PN_array:
    print("PN_id:",pn["id"],"  PN_kj:",pn["Kj"])
'''
# 做连接关系
PN_array = RU_to_PN(RU_array, PN_array)
User_array, RU_array = User_to_RU(User_array, RU_array)
User_array, PN_array = User_to_PN(User_array, RU_array, PN_array)
# 展示函数
#pos_show(RU_array,PN_array,User_array)
# 计算时延
for u in User_array:
    if u["id"] == 0:
        continue
    u_rk,u_tr = T_tr(u)
    u_tp = T_process(u,PN_array)
    u["Rk"] = u_rk
    u["Tr"] = u_tr
    u["Tp"] = u_tp
#计算功率
for r in RU_array:
    if r["id"] == 0:
        continue
    r_pm = P_m(r)
    r["Pm"] = r_pm
for p in PN_array:
    p_pj = P_j(p,User_array)
    p["Pj"] = p_pj

ee = EE(User_array,RU_array,PN_array)
print("ee:",ee)
pos_show(User_array,RU_array,PN_array)
# 通信参数