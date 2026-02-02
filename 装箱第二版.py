import json
import math
import random
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 定义点类型
Point = Tuple[float, float]

@dataclass
class Rectangle:
    """表示矩形物体"""
    center: Point          # 矩形中心坐标 (x, y)
    length: float          # 长度（沿angle=0时的x轴方向）
    width: float           # 宽度（沿angle=0时的y轴方向）
    angle: float = 0       # 旋转角度（弧度）
    
    def __post_init__(self):
        # 存储名称以便调试
        self.name = ""
    
    def get_corners(self) -> List[Point]:
        """返回矩形的四个角点（顺时针）"""
        cx, cy = self.center
        half_l = self.length / 2
        half_w = self.width / 2
        
        # 旋转矩阵
        cos_a = math.cos(self.angle)
        sin_a = math.sin(self.angle)
        
        # 未旋转时的四个角点
        corners_local = [
            (-half_l, -half_w),
            (half_l, -half_w),
            (half_l, half_w),
            (-half_l, half_w)
        ]
        
        # 应用旋转
        corners = []
        for dx, dy in corners_local:
            x_rot = cx + dx * cos_a - dy * sin_a
            y_rot = cy + dx * sin_a + dy * cos_a
            corners.append((x_rot, y_rot))
        
        return corners
    
    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """返回AABB包围盒: (xmin, ymin, xmax, ymax)"""
        corners = self.get_corners()
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        return min(xs), min(ys), max(xs), max(ys)
    
    def get_axis_aligned_dimensions(self) -> Tuple[float, float]:
        """获取轴对齐后的包围盒尺寸"""
        xmin, ymin, xmax, ymax = self.get_bounding_box()
        return (xmax - xmin, ymax - ymin)

class GeometryUtils:
    """几何计算工具类"""
    
    @staticmethod
    def point_in_polygon(point: Point, polygon: List[Point]) -> bool:
        """射线法判断点是否在多边形内"""
        x, y = point
        inside = False
        n = len(polygon)
        
        for i in range(n):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % n]
            
            # 检查点是否在线段上
            if (abs((y2 - y1) * (x - x1) - (x2 - x1) * (y - y1)) < 1e-6 and
                min(x1, x2) <= x <= max(x1, x2) and
                min(y1, y2) <= y <= max(y1, y2)):
                return True
            
            # 射线法核心逻辑
            if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
                inside = not inside
        
        return inside
    
    @staticmethod
    def segment_intersect(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
        """判断线段p1p2和p3p4是否相交（端点相交也算）"""
        def orientation(p, q, r):
            val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
            if abs(val) < 1e-6:
                return 0  # 共线
            return 1 if val > 0 else 2  # 顺时针或逆时针
        
        o1 = orientation(p1, p2, p3)
        o2 = orientation(p1, p2, p4)
        o3 = orientation(p3, p4, p1)
        o4 = orientation(p3, p4, p2)
        
        if o1 != o2 and o3 != o4:
            return True
        
        # 特殊情况：共线且重叠
        if (o1 == 0 and GeometryUtils.on_segment(p1, p3, p2)) or \
           (o2 == 0 and GeometryUtils.on_segment(p1, p4, p2)) or \
           (o3 == 0 and GeometryUtils.on_segment(p3, p1, p4)) or \
           (o4 == 0 and GeometryUtils.on_segment(p3, p2, p4)):
            return True
        
        return False
    
    @staticmethod
    def on_segment(p: Point, q: Point, r: Point) -> bool:
        """判断点q是否在线段pr上"""
        return (min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and
                min(p[1], r[1]) <= q[1] <= max(p[1], r[1]))
    
    @staticmethod
    def polygon_contains_rect(rect: Rectangle, polygon: List[Point]) -> bool:
        """判断矩形是否完全在多边形内部（允许边重合）"""
        # 检查所有角点是否都在多边形内
        corners = rect.get_corners()
        for corner in corners:
            if not GeometryUtils.point_in_polygon(corner, polygon):
                return False
        
        # 检查矩形边是否与多边形边相交（除了端点接触）
        rect_edges = [
            (corners[0], corners[1]),
            (corners[1], corners[2]),
            (corners[2], corners[3]),
            (corners[3], corners[0])
        ]
        
        n = len(polygon)
        for rect_edge in rect_edges:
            for i in range(n):
                poly_edge = (polygon[i], polygon[(i + 1) % n])
                # 检查是否相交但不是端点接触
                if GeometryUtils.segments_intersect_properly(rect_edge[0], rect_edge[1], 
                                                          poly_edge[0], poly_edge[1]):
                    return False
        
        return True
    
    @staticmethod
    def segments_intersect_properly(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
        """检查线段是否真正相交（排除端点接触的情况）"""
        if not GeometryUtils.segment_intersect(p1, p2, p3, p4):
            return False
        
        # 排除端点接触的情况
        if p1 == p3 or p1 == p4 or p2 == p3 or p2 == p4:
            return False
        
        return True
    
    @staticmethod
    def rects_overlap(rect1: Rectangle, rect2: Rectangle) -> bool:
        """使用分离轴定理判断两个旋转矩形是否重叠"""
        def project_rect(rect: Rectangle, axis: Tuple[float, float]) -> Tuple[float, float]:
            """将矩形投影到轴上，返回投影区间"""
            corners = rect.get_corners()
            ax, ay = axis
            projections = []
            for x, y in corners:
                proj = x * ax + y * ay
                projections.append(proj)
            return min(projections), max(projections)
        
        def get_axes(rect: Rectangle) -> List[Tuple[float, float]]:
            """获取矩形的分离轴"""
            corners = rect.get_corners()
            axes = []
            
            # 矩形的两条边方向
            for i in range(2):
                x1, y1 = corners[i]
                x2, y2 = corners[(i + 1) % 4]
                dx = x2 - x1
                dy = y2 - y1
                length = math.hypot(dx, dy)
                if length > 0:
                    axes.append((-dy / length, dx / length))  # 法线方向
        
            return axes
        
        # 获取两个矩形的所有分离轴
        axes = get_axes(rect1) + get_axes(rect2)
        
        # 检查每个分离轴
        for axis in axes:
            # 归一化轴
            ax, ay = axis
            length = math.hypot(ax, ay)
            if length > 0:
                ax, ay = ax / length, ay / length
            
            # 投影两个矩形
            min1, max1 = project_rect(rect1, (ax, ay))
            min2, max2 = project_rect(rect2, (ax, ay))
            
            # 检查投影是否重叠（允许微小重叠，如1e-3，表示边接触）
            if max1 < min2 - 1e-3 or max2 < min1 - 1e-3:
                return False  # 存在分离轴
        
        return True  # 所有轴都有重叠
    
    @staticmethod
    def rect_in_polygon(rect: Rectangle, polygon: List[Point]) -> bool:
        """判断矩形是否在多边形内（更严格的检查）"""
        # 检查所有角点
        corners = rect.get_corners()
        for corner in corners:
            if not GeometryUtils.point_in_polygon(corner, polygon):
                return False
        
        return True
    
    @staticmethod
    def polygon_area(polygon: List[Point]) -> float:
        """计算多边形面积"""
        area = 0
        n = len(polygon)
        for i in range(n):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % n]
            area += x1 * y2 - x2 * y1
        return abs(area) / 2
    
    @staticmethod
    def line_angle(p1: Point, p2: Point) -> float:
        """计算线段的角度（弧度）"""
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return math.atan2(dy, dx)
    
    @staticmethod
    def distance_point_to_line(point: Point, line_p1: Point, line_p2: Point) -> float:
        """计算点到直线的距离"""
        x0, y0 = point
        x1, y1 = line_p1
        x2, y2 = line_p2
        
        # 直线长度
        line_length = math.hypot(x2 - x1, y2 - y1)
        if line_length < 1e-6:
            return math.hypot(x0 - x1, y0 - y1)
        
        # 点到直线的距离公式
        distance = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1) / line_length
        return distance
    
    @staticmethod
    def is_point_on_line_segment(point: Point, line_p1: Point, line_p2: Point, tol: float = 1e-3) -> bool:
        """判断点是否在线段上（考虑容差）"""
        x, y = point
        x1, y1 = line_p1
        x2, y2 = line_p2
        
        # 检查点是否在线段的包围盒内
        if x < min(x1, x2) - tol or x > max(x1, x2) + tol or \
           y < min(y1, y2) - tol or y > max(y1, y2) + tol:
            return False
        
        # 检查点到直线的距离
        distance = GeometryUtils.distance_point_to_line(point, line_p1, line_p2)
        return distance <= tol

class PackingSolver:
    """装箱求解器"""
    
    def __init__(self, boundary: List[Point], door: List[Point], 
                 is_open_inward: bool, items: Dict[str, List[float]]):
        """
        参数:
        - boundary: 轮廓点列表
        - door: 门的两端点 [(x1, y1), (x2, y2)]
        - is_open_inward: 是否内开门
        - items: 物品字典 {name: [length, width]}
        """
        self.boundary = boundary
        self.door = door
        self.is_open_inward = is_open_inward
        self.items = items
        
        # 门相关参数
        self.door_width = math.hypot(door[1][0] - door[0][0], door[1][1] - door[0][1])
        self.door_block = None
        
        # 解决方案
        self.solution = {}
        self.rectangles = {}  # name -> Rectangle对象
        
        # 生成阻挡区域（如果是内开门）
        if is_open_inward:
            self.door_block = self._create_door_block_correct()
        
        # 物品放置优先级（冰箱优先，然后按面积从大到小）
        self._setup_item_priority()
        
        # 搜索参数
        self.search_step = 200  # 搜索步长
        self.max_candidates = 100  # 每物品最大候选位置数（增加以支持更多角度）
        self.angle_step = math.pi / 180  # 角度采样步长：15度
        self.wall_angle_tolerance = math.pi / 36  # 5度，与墙对齐的容差
        
        print(f"轮廓面积: {GeometryUtils.polygon_area(boundary):.0f}")
        print(f"门宽: {self.door_width:.1f}")
        print(f"内开门: {is_open_inward}")
        if is_open_inward and self.door_block:
            print(f"门阻挡区域面积: {GeometryUtils.polygon_area(self.door_block):.0f}")
    
    def _setup_item_priority(self):
        """设置物品放置优先级"""
        # 计算面积并排序
        item_list = []
        for name, (length, width) in self.items.items():
            area = length * width
            # 冰箱最高优先级
            priority = 0 if "fridge" in name.lower() else 1
            item_list.append((priority, -area, name, length, width))
        
        # 排序: 先按优先级，再按面积从大到小
        item_list.sort()
        self.priority_items = [(name, length, width) for _, _, name, length, width in item_list]
        
        print("物品放置优先级:")
        for i, (name, length, width) in enumerate(self.priority_items):
            print(f"  {i+1}. {name}: {length}x{width} (面积: {length*width})")
    
    def _create_door_block_correct(self) -> List[Point]:
        """创建正确的内开门阻挡区域"""
        (x1, y1), (x2, y2) = self.door
        
        # 计算门的向量和长度
        dx = x2 - x1
        dy = y2 - y1
        door_length = math.hypot(dx, dy)
        
        if door_length < 1e-6:
            return None
        
        # 门的单位方向向量
        ux, uy = dx / door_length, dy / door_length
        
        # 计算门的中点
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        
        # 计算垂直于门的两个可能方向
        perp1 = (-uy, ux)   # 顺时针旋转90度
        perp2 = (uy, -ux)   # 逆时针旋转90度
        
        # 测试哪个方向指向房间内部
        test_offset = 100  # 测试偏移量
        
        # 测试点1
        test1 = (mid_x + perp1[0] * test_offset, mid_y + perp1[1] * test_offset)
        # 测试点2
        test2 = (mid_x + perp2[0] * test_offset, mid_y + perp2[1] * test_offset)
        
        # 判断哪个点在多边形内部
        test1_inside = GeometryUtils.point_in_polygon(test1, self.boundary)
        test2_inside = GeometryUtils.point_in_polygon(test2, self.boundary)
        
        if test1_inside and not test2_inside:
            inward_normal = perp1
        elif test2_inside and not test1_inside:
            inward_normal = perp2
        else:
            # 如果两个方向都在内部或都不在，选择与边界更一致的方向
            inward_normal = perp1  # 默认
        
        # 创建阻挡区域：正方形，边长=门宽
        # 一边与门重合，另一边沿法线方向向内延伸门宽
        
        # 正方形的四个角点：
        # P1: 门的起点
        p1 = (x1, y1)
        
        # P2: 门的终点
        p2 = (x2, y2)
        
        # P3: 从门的终点沿法线方向延伸门宽
        p3 = (x2 + inward_normal[0] * door_length,
              y2 + inward_normal[1] * door_length)
        
        # P4: 从门的起点沿法线方向延伸门宽
        p4 = (x1 + inward_normal[0] * door_length,
              y1 + inward_normal[1] * door_length)
        
        return [p1, p2, p3, p4]
    
    def _is_valid_position(self, rect: Rectangle, placed_rects: Dict[str, Rectangle]) -> bool:
        """检查矩形位置是否有效"""
        # 1. 检查是否在边界内
        if not GeometryUtils.rect_in_polygon(rect, self.boundary):
            return False
        
        # 2. 检查是否在门阻挡区内
        if self.door_block:
            # 检查矩形是否与门阻挡区域重叠
            rect_corners = rect.get_corners()
            for corner in rect_corners:
                if GeometryUtils.point_in_polygon(corner, self.door_block):
                    return False
            
            # 检查矩形边是否与阻挡区域相交
            rect_edges = [
                (rect_corners[0], rect_corners[1]),
                (rect_corners[1], rect_corners[2]),
                (rect_corners[2], rect_corners[3]),
                (rect_corners[3], rect_corners[0])
            ]
            
            n = len(self.door_block)
            for rect_edge in rect_edges:
                for i in range(n):
                    block_edge = (self.door_block[i], self.door_block[(i + 1) % n])
                    if GeometryUtils.segment_intersect(rect_edge[0], rect_edge[1], 
                                                      block_edge[0], block_edge[1]):
                        return False
        
        # 3. 检查是否与其他已放置矩形重叠
        for other_name, other_rect in placed_rects.items():
            if GeometryUtils.rects_overlap(rect, other_rect):
                return False
        
        # 4. 特殊约束：冰箱开门边
        if "fridge" in rect.name:
            if not self._check_fridge_constraint(rect, placed_rects):
                return False
        
        return True
    
    def _check_fridge_constraint(self, fridge: Rectangle, placed_rects: Dict[str, Rectangle]) -> bool:
        """检查冰箱开门边约束"""
        # 假设冰箱的开门边是length边，且朝向最近的墙
        # 这里简化实现：确保开门方向有足够空间
        
        # 计算冰箱离最近墙的距离
        min_distance = float('inf')
        nearest_wall = None
        
        for i in range(len(self.boundary)):
            p1 = self.boundary[i]
            p2 = self.boundary[(i + 1) % len(self.boundary)]
            
            # 计算冰箱中心到墙的距离
            dist = self._point_to_segment_distance(fridge.center, p1, p2)
            if dist < min_distance:
                min_distance = dist
                nearest_wall = (p1, p2)
        
        # 如果冰箱贴墙放置，确保开门边不靠墙
        if min_distance < 50:  # 贴墙阈值
            # 判断冰箱哪条边靠近墙
            # 这里简化，实际应根据冰箱方向判断
            return True
        
        return True
    
    def _point_to_segment_distance(self, point: Point, p1: Point, p2: Point) -> float:
        """计算点到线段的最短距离"""
        x, y = point
        x1, y1 = p1
        x2, y2 = p2
        
        # 计算线段长度
        l2 = (x2 - x1)**2 + (y2 - y1)**2
        if l2 == 0:
            return math.hypot(x - x1, y - y1)
        
        # 计算投影参数
        t = ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / l2
        t = max(0, min(1, t))
        
        # 计算投影点
        proj_x = x1 + t * (x2 - x1)
        proj_y = y1 + t * (y2 - y1)
        
        return math.hypot(x - proj_x, y - proj_y)
    
    def _generate_candidate_positions(self, length: float, width: float, 
                                     placed_rects: Dict[str, Rectangle]) -> List[Tuple[Point, float]]:
        """生成候选位置（中心点 + 旋转角度）"""
        candidates = []
        
        # 1. 沿墙候选位置（考虑斜边）
        wall_candidates = self._generate_wall_positions(length, width)
        candidates.extend(wall_candidates)
        
        # 2. 标准角度候选位置（0, 90度）
        standard_candidates = self._generate_standard_positions(length, width)
        candidates.extend(standard_candidates)
        
        # 3. 随机角度候选位置（增加多样性）
        random_candidates = self._generate_random_positions(length, width)
        candidates.extend(random_candidates)
        
        # 去重
        unique_candidates = []
        seen = set()
        for center, angle in candidates:
            key = (round(center[0], 1), round(center[1], 1), round(angle, 3))
            if key not in seen:
                seen.add(key)
                unique_candidates.append((center, angle))
        
        # 随机排序以增加多样性
        random.shuffle(unique_candidates)
        
        return unique_candidates[:self.max_candidates]
    
    def _generate_wall_positions(self, length: float, width: float) -> List[Tuple[Point, float]]:
        """生成沿墙的候选位置（考虑斜边角度）"""
        candidates = []
        margin = 0  # 离墙距离
        
        n = len(self.boundary)
        for i in range(n):
            p1 = self.boundary[i]
            p2 = self.boundary[(i + 1) % n]
            
            # 跳过门所在的墙（如果是内开门）
            if self.is_open_inward:
                door_p1, door_p2 = self.door
                if (abs(p1[0] - door_p1[0]) < 1e-3 and abs(p1[1] - door_p1[1]) < 1e-3 and
                    abs(p2[0] - door_p2[0]) < 1e-3 and abs(p2[1] - door_p2[1]) < 1e-3):
                    continue
            
            # 计算墙的方向和长度
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            wall_length = math.hypot(dx, dy)
            wall_angle = math.atan2(dy, dx)
            
            if wall_length < min(length, width):
                continue  # 墙太短
            
            # 墙的法线方向（指向内部）
            perp_x = -dy / wall_length if wall_length > 0 else 0
            perp_y = dx / wall_length if wall_length > 0 else 0
            
            # 测试法线方向是否指向内部
            test_point = ((p1[0] + p2[0]) / 2 + perp_x * 10,
                         (p1[1] + p2[1]) / 2 + perp_y * 10)
            if not GeometryUtils.point_in_polygon(test_point, self.boundary):
                # 反向
                perp_x, perp_y = -perp_x, -perp_y
            
            # 沿墙采样
            step = max(length, width) / 3
            num_steps = int(wall_length / step) + 1
            
            for j in range(num_steps):
                t = j / max(1, num_steps - 1)
                wall_x = p1[0] + t * dx
                wall_y = p1[1] + t * dy
                
                # 尝试两种对齐方式：长边贴墙或短边贴墙
                for use_long_side in [True, False]:
                    if use_long_side:
                        item_angle = wall_angle  # 长边平行于墙
                        offset_distance = margin + width / 2
                    else:
                        item_angle = wall_angle + math.pi / 2  # 短边平行于墙
                        offset_distance = margin + length / 2
                    
                    # 计算候选中心点
                    center_x = wall_x + perp_x * offset_distance
                    center_y = wall_y + perp_y * offset_distance
                    
                    # 确保点在边界内
                    if GeometryUtils.point_in_polygon((center_x, center_y), self.boundary):
                        candidates.append(((center_x, center_y), item_angle))
        
        return candidates
    
    def _generate_standard_positions(self, length: float, width: float) -> List[Tuple[Point, float]]:
        """生成标准角度的候选位置（0度，90度）"""
        candidates = []
        
        # 计算轮廓的包围盒
        xs = [p[0] for p in self.boundary]
        ys = [p[1] for p in self.boundary]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        # 计算可用空间
        margin = max(length, width) / 2 + 50
        x_start = x_min + margin
        x_end = x_max - margin
        y_start = y_min + margin
        y_end = y_max - margin
        
        if x_end <= x_start or y_end <= y_start:
            return candidates
        
        # 生成网格点
        step = self.search_step
        num_x = max(2, int((x_end - x_start) / step))
        num_y = max(2, int((y_end - y_start) / step))
        
        for angle in [0, math.pi/2]:  # 0度和90度
            for i in range(num_x):
                for j in range(num_y):
                    x = x_start + i * (x_end - x_start) / max(1, num_x - 1)
                    y = y_start + j * (y_end - y_start) / max(1, num_y - 1)
                    
                    # 确保点在边界内且不在门阻挡区
                    if GeometryUtils.point_in_polygon((x, y), self.boundary):
                        if self.door_block:
                            if not GeometryUtils.point_in_polygon((x, y), self.door_block):
                                candidates.append(((x, y), angle))
                        else:
                            candidates.append(((x, y), angle))
        
        return candidates
    
    def _generate_random_positions(self, length: float, width: float) -> List[Tuple[Point, float]]:
        """生成随机角度和位置的候选"""
        candidates = []
        
        # 计算轮廓的包围盒
        xs = [p[0] for p in self.boundary]
        ys = [p[1] for p in self.boundary]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        # 生成随机候选
        num_random = 20  # 每个物品的随机候选数
        
        for _ in range(num_random):
            # 随机角度
            angle = random.uniform(0, 2 * math.pi)
            
            # 随机位置
            x = random.uniform(x_min, x_max)
            y = random.uniform(y_min, y_max)
            
            # 确保点在边界内且不在门阻挡区
            if GeometryUtils.point_in_polygon((x, y), self.boundary):
                if self.door_block:
                    if not GeometryUtils.point_in_polygon((x, y), self.door_block):
                        candidates.append(((x, y), angle))
                else:
                    candidates.append(((x, y), angle))
        
        return candidates
    
    def solve(self, max_iterations: int = 10000) -> bool:
        """回溯搜索求解"""
        placed_rects = {}
        
        # 记录搜索统计
        self.search_stats = {
            'total_candidates': 0,
            'valid_candidates': 0,
            'backtrack_count': 0
        }
        
        def backtrack(idx: int) -> bool:
            if idx >= len(self.priority_items):
                return True
            
            name, length, width = self.priority_items[idx]
            
            # 生成候选位置
            candidates = self._generate_candidate_positions(length, width, placed_rects)
            self.search_stats['total_candidates'] += len(candidates)
            
            # 尝试候选位置
            for center, angle in candidates:
                # 创建矩形对象
                rect = Rectangle(center, length, width, angle)
                rect.name = name
                
                # 检查位置有效性
                if self._is_valid_position(rect, placed_rects):
                    self.search_stats['valid_candidates'] += 1
                    
                    # 放置矩形
                    placed_rects[name] = rect
                    
                    # 递归放置下一个
                    if backtrack(idx + 1):
                        return True
                    
                    # 回溯
                    self.search_stats['backtrack_count'] += 1
                    del placed_rects[name]
            
            return False
        
        # 开始搜索
        print(f"\n开始搜索，物品数量: {len(self.priority_items)}")
        success = backtrack(0)
        
        if success:
            # 存储解决方案
            for name, rect in placed_rects.items():
                self.solution[name] = {
                    "center": [round(rect.center[0], 2), round(rect.center[1], 2)],
                    "angle": round(math.degrees(rect.angle) % 360, 1),  # 转换为度数
                    "length": rect.length,
                    "width": rect.width
                }
            self.rectangles = placed_rects
        
        # 输出搜索统计
        print(f"搜索统计:")
        print(f"  总候选位置: {self.search_stats['total_candidates']}")
        print(f"  有效候选位置: {self.search_stats['valid_candidates']}")
        print(f"  回溯次数: {self.search_stats['backtrack_count']}")
        
        return success
    
    def get_solution(self) -> Dict:
        """返回解决方案"""
        return {
            "feasible": len(self.solution) == len(self.items),
            "placements": self.solution
        }
    
    def visualize(self, save_path: str = None):
        """可视化解决方案"""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
            
            # ===== 左侧：整体布局 =====
            # 绘制边界
            boundary_x = [p[0] for p in self.boundary] + [self.boundary[0][0]]
            boundary_y = [p[1] for p in self.boundary] + [self.boundary[0][1]]
            ax1.plot(boundary_x, boundary_y, 'k-', linewidth=2, label='轮廓边界')
            ax1.fill(boundary_x, boundary_y, 'lightgray', alpha=0.3)
            
            # 绘制门
            door_x = [p[0] for p in self.door]
            door_y = [p[1] for p in self.door]
            ax1.plot(door_x, door_y, 'r-', linewidth=4, label='门')
            
            # 绘制门阻挡区域（如果有）
            if self.door_block:
                block_x = [p[0] for p in self.door_block] + [self.door_block[0][0]]
                block_y = [p[1] for p in self.door_block] + [self.door_block[0][1]]
                ax1.fill(block_x, block_y, 'r', alpha=0.3, label='门阻挡区域')
                
                # 标记门宽
                (x1, y1), (x2, y2) = self.door
                door_width = math.hypot(x2 - x1, y2 - y1)
                ax1.text((x1 + x2) / 2, (y1 + y2) / 2, 
                        f'门宽: {door_width:.1f}', 
                        fontsize=10, color='red', ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
            
            # 绘制已放置的矩形
            colors = plt.cm.tab10.colors
            for i, (name, rect) in enumerate(self.rectangles.items()):
                corners = rect.get_corners()
                corners.append(corners[0])
                
                x = [p[0] for p in corners]
                y = [p[1] for p in corners]
                
                color = colors[i % len(colors)]
                ax1.fill(x, y, alpha=0.5, color=color)
                ax1.plot(x, y, '-', color=color, linewidth=2)
                
                # 标注名称和尺寸
                label = f'{name}\n{rect.length}x{rect.width}'
                ax1.text(rect.center[0], rect.center[1], label, 
                        ha='center', va='center', fontsize=9, fontweight='bold')
                
                # 标记旋转角度
                angle_deg = round(math.degrees(rect.angle) % 360, 1)
                if abs(angle_deg) > 1e-3:
                    ax1.text(rect.center[0], rect.center[1] - 50, 
                            f'旋转 {angle_deg}°', 
                            ha='center', va='top', fontsize=8, color='blue')
                
                # 标记中心点
                ax1.plot(rect.center[0], rect.center[1], 'ko', markersize=4)
            
            ax1.set_aspect('equal')
            ax1.set_xlabel('X坐标')
            ax1.set_ylabel('Y坐标')
            ax1.set_title('物品布局方案（支持任意角度旋转）')
            ax1.legend(loc='upper left')
            ax1.grid(True, alpha=0.3)
            
            # ===== 右侧：详细信息 =====
            ax2.axis('off')
            
            # 显示解决方案信息
            info_text = f"解决方案状态: {'可行' if len(self.solution) == len(self.items) else '不可行'}\n"
            info_text += f"已放置物品: {len(self.solution)}/{len(self.items)}\n"
            info_text += f"轮廓面积: {GeometryUtils.polygon_area(self.boundary):.0f}\n"
            info_text += f"门类型: {'内开门' if self.is_open_inward else '外开门'}\n"
            
            if self.door_block:
                info_text += f"门阻挡区域面积: {GeometryUtils.polygon_area(self.door_block):.0f}\n"
            
            info_text += "\n物品放置详情:\n"
            for name, data in self.solution.items():
                info_text += f"- {name}:\n"
                info_text += f"  中心: ({data['center'][0]:.1f}, {data['center'][1]:.1f})\n"
                info_text += f"  尺寸: {data['length']}x{data['width']}\n"
                info_text += f"  角度: {data['angle']}°\n"
            
            # 显示搜索统计
            if hasattr(self, 'search_stats'):
                info_text += f"\n搜索统计:\n"
                info_text += f"  总候选位置: {self.search_stats['total_candidates']}\n"
                info_text += f"  有效候选位置: {self.search_stats['valid_candidates']}\n"
                info_text += f"  回溯次数: {self.search_stats['backtrack_count']}\n"
            
            ax2.text(0.05, 0.95, info_text, transform=ax2.transAxes,
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            plt.suptitle('2D装箱问题解决方案（任意角度支持）', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"图表已保存至: {save_path}")
            
            plt.show()
            
        except ImportError:
            print("Matplotlib未安装，无法可视化")
            print("请安装: pip install matplotlib")

def load_input_from_file(filename: str) -> Dict:
    """从JSON文件加载输入数据"""
    with open(filename, 'r') as f:
        data = json.load(f)
    
    # 转换数据格式
    boundary = [tuple(point) for point in data['boundary']]
    door = [tuple(point) for point in data['door']]
    is_open_inward = data['isOpenInward']
    items = data['algoToPlace']
    
    return {
        'boundary': boundary,
        'door': door,
        'is_open_inward': is_open_inward,
        'items': items
    }

def save_solution_to_file(solution: Dict, filename: str = 'solution4.json'):
    """保存解决方案到文件"""
    with open(filename, 'w') as f:
        json.dump(solution, f, indent=2, ensure_ascii=False)
    print(f"解决方案已保存至: {filename}")

def main():
    """主函数"""
    # 从文件加载数据
    
    input_data = load_input_from_file('example2.json')
    print("成功加载输入文件")
    
    
    # 创建求解器
    solver = PackingSolver(
        boundary=input_data['boundary'],
        door=input_data['door'],
        is_open_inward=input_data['is_open_inward'],
        items=input_data['items']
    )
    
    # 求解
    print("\n开始求解装箱问题...")
    success = solver.solve()
    
    # 输出结果
    result = solver.get_solution()
    print("\n" + "="*50)
    print("解决方案:")
    print("="*50)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    
    if success:
        print("\n✅ 所有物品放置成功!")
        print(f"   共放置 {len(result['placements'])} 个物品")
        
        # 计算总面积
        total_area = 0
        for name, data in result['placements'].items():
            total_area += data['length'] * data['width']
        
        contour_area = GeometryUtils.polygon_area(input_data['boundary'])
        utilization = total_area / contour_area * 100
        print(f"   物品总面积: {total_area:.0f}")
        print(f"   轮廓总面积: {contour_area:.0f}")
        print(f"   空间利用率: {utilization:.1f}%")
        
        # 保存解决方案
        save_solution_to_file(result, 'solution_output.json')
        
        # 可视化
        try:
            solver.visualize('layout_visualization.png')
        except:
            print("可视化失败，继续执行...")
    else:
        print("\n❌ 无法放置所有物品")
        print(f"   成功放置 {len(result['placements'])}/{len(input_data['items'])} 个物品")
        
        # 显示已放置的物品
        if result['placements']:
            print("\n已放置的物品:")
            for name, data in result['placements'].items():
                print(f"   - {name}: ({data['center'][0]:.1f}, {data['center'][1]:.1f}), "
                      f"角度: {data['angle']}°")
    
    return result

if __name__ == "__main__":
    # 设置随机种子以便重现结果
    random.seed(42)
    
    # 运行主程序
    result = main()