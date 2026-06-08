import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import streamlit as st
import folium
from streamlit_folium import st_folium
import time
import os

# ==========================================
#  1. 網頁頁面基本設定 (UI Layout)
# ==========================================
st.set_page_config(layout="wide", page_title="雙車隊宮廟參拜排班決策系統")

st.title("應用 TSP 模式與演算法求解候選人拜票路線問題")
st.markdown("本系統提供多種交通網路與作業研究之演算法切換，求解雙車隊 ($m=2$) 之旅行推銷員問題 (mTSP)，並自動生成各車隊專屬時間鏈時刻表。")
st.markdown("---")

# ==========================================
#  2. 讀取資料與路徑設定 (Data Import)
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
path_dist = os.path.join(current_dir, '宮廟距離矩陣.xlsx')
path_time = os.path.join(current_dir, '宮廟旅行時間矩陣.xlsx')

@st.cache_data
def load_data():
    df_dist = pd.read_excel(path_dist)
    df_time = pd.read_excel(path_time)
    
    # 第一欄直接就是最正確的宮廟名稱
    locations = df_dist.iloc[:, 0].dropna().astype(str).tolist()
    num_locations = len(locations)
    
    # 精準切出 18x18 的純數字矩陣 (從第二欄開始切)
    dist_matrix = df_dist.iloc[0:num_locations, 1:num_locations+1].values.astype(float)
    time_matrix = df_time.iloc[0:num_locations, 1:num_locations+1].values.astype(float)
    
    # 台中 18 個宮廟的精準經緯度（地圖打點用）
    coords_dict = {
        "南屯萬和宮": [24.1373, 120.6385], "大甲鎮瀾宮": [24.3452, 120.6238],
        "清水紫雲巖": [24.2690, 120.5732], "梧棲浩天宮": [24.2323, 120.5401],
        "豐原慈濟宮": [24.2519, 120.7183], "龍井新庄永順宮": [24.1866, 120.5702],
        "東勢東聖宮": [24.2541, 120.8252], "沙鹿玉皇殿": [24.2403, 120.5644],
        "大肚瑞安宮": [24.1612, 120.5513], "社口萬興宮": [24.2464, 120.6775],
        "西屯福壽宮": [24.1831, 120.6133], "南區醒修宮": [24.1293, 120.6756],
        "北屯紫微宮": [24.1751, 120.6923], "太平聖和宮": [24.1292, 120.7301],
        "北區明德宮天聖堂": [24.1623, 120.6791], "潭子潭水亭觀音廟": [24.2123, 120.7058],
        "中區順天宮輔順將軍廟": [24.1412, 120.6723], "大里杙福興宮": [24.0993, 120.6781]
    }
    
    depot_index = locations.index("南屯萬和宮")
    return locations, num_locations, dist_matrix, time_matrix, coords_dict, depot_index

try:
    locations, num_locations, dist_matrix, time_matrix, coords_dict, depot = load_data()
except Exception as e:
    st.error(f"❌ 檔案讀取或解析失敗！請確認這兩個 Excel 檔案是否與 app.py 放在同一個資料夾。")
    st.error(f"錯誤詳細訊息: {e}")
    st.stop()

# ==========================================
#  3. 網頁側邊欄：方法論與參數切換 (Sidebar Controls)
# ==========================================
st.sidebar.header("🎯 選擇排班規劃模式")
selected_mode = st.sidebar.selectbox(
    "請選擇分析方法：",
    [
        "原始場站分布圖 (無路線)",
        "Gurobi 數學規劃精確解", 
        "mTSP 節省演算法 (Savings Algorithm)", 
        "mTSP 最近鄰居法 (Nearest Neighbor)",
        "蟻群演算法 (ACO) - 隨機動態尋路"
    ]
)

# 建立控制變數
should_render = True  
num_runs, num_iterations, num_ants, alpha, beta, rho, Q = [None]*7

if selected_mode == "蟻群演算法 (ACO) - 隨機動態尋路":
    st.sidebar.markdown("---")
    st.sidebar.subheader("🐜 ACO 演算法參數微調")
    num_runs = st.sidebar.slider("執行次數 (Runs)", 10, 100, 30)
    num_iterations = st.sidebar.slider("每輪迭代次數 (Iterations)", 50, 300, 150)
    num_ants = st.sidebar.slider("螞蟻數量 (Ants)", 10, 30, 18)
    alpha = st.sidebar.slider("費洛盟重要性 (Alpha)", 0.0, 5.0, 1.0)
    beta = st.sidebar.slider("距離啟發重要性 (Beta)", 0.0, 5.0, 2.0)
    rho = st.sidebar.slider("費洛盟蒸發率 (Rho)", 0.1, 0.9, 0.5)
    Q = 100.0
    
    run_aco_btn = st.sidebar.button("🚗 開始元啟發式尋路運算")
    if not run_aco_btn:
        should_render = False
        st.info("👈 蟻群演算法包含隨機動態尋路核心，請調整完左側參數後，點擊「開始元啟發式尋路運算」按鈕。")
else:
    # 🛠️ 修正處：移除原本的 st.sidebar.success("已即時動態自動對齊")，保持側邊欄極簡乾淨
    pass

# ==========================================
#  4. 演算法運算核心盒 (ACO Engine)
# ==========================================
def run_aco():
    visibility = np.zeros_like(dist_matrix)
    for i in range(num_locations):
        for j in range(num_locations):
            if i != j and dist_matrix[i][j] > 0:
                visibility[i][j] = 1.0 / dist_matrix[i][j]

    final_routes = []
    final_distance = float('inf')
    progress_bar = st.progress(0)
    status_text = st.empty()

    for run in range(num_runs):
        pheromone = np.ones((num_locations, num_locations))
        best_tsp_tour = []
        best_total_distance = float('inf')
        
        for iteration in range(num_iterations):
            all_ant_tours = []
            all_ant_distances = []
            for ant in range(num_ants):
                unvisited = set(range(1, num_locations))
                current_node = random.choice(list(unvisited))
                ant_tour = [current_node]
                unvisited.remove(current_node)
                
                while unvisited:
                    unvisited_list = list(unvisited)
                    probabilities = []
                    for next_node in unvisited_list:
                        p = (pheromone[current_node][next_node] ** alpha) * (visibility[current_node][next_node] ** beta)
                        probabilities.append(p)
                    sum_p = sum(probabilities)
                    probabilities = [p / sum_p for p in probabilities] if sum_p > 0 else [1.0/len(unvisited_list)]*len(unvisited_list)
                    next_node = random.choices(unvisited_list, weights=probabilities, k=1)[0]
                    ant_tour.append(next_node)
                    unvisited.remove(next_node)
                    current_node = next_node
                    
                ant_dist = 0
                for k in range(len(ant_tour)):
                    ant_dist += dist_matrix[ant_tour[k]][ant_tour[(k+1) % len(ant_tour)]]
                all_ant_tours.append(ant_tour)
                all_ant_distances.append(ant_dist)
                
                if ant_dist < best_total_distance:
                    best_total_distance = ant_dist
                    best_tsp_tour = ant_tour

            pheromone *= (1.0 - rho)
            for ant in range(num_ants):
                tour = all_ant_tours[ant]
                dist = all_ant_distances[ant]
                delta = Q / dist
                for k in range(len(tour)):
                    pheromone[tour[k]][tour[(k+1) % len(tour)]] += delta
                    pheromone[tour[(k+1) % len(tour)]][tour[k]] += delta

        # 兩階段斷點優化
        run_best_distance = float('inf')
        run_best_routes = []
        for cut_idx in range(1, len(best_tsp_tour)):
            route1 = best_tsp_tour[:cut_idx]
            route2 = best_tsp_tour[cut_idx:]
            
            dist1 = dist_matrix[depot][route1[0]]
            for i in range(len(route1) - 1): dist1 += dist_matrix[route1[i]][route1[i+1]]
            dist1 += dist_matrix[route1[-1]][depot]
            
            dist2 = dist_matrix[depot][route2[0]]
            for i in range(len(route2) - 1): dist2 += dist_matrix[route2[i]][route2[i+1]]
            dist2 += dist_matrix[route2[-1]][depot]
            
            current_total = dist1 + dist2
            if current_total < run_best_distance:
                run_best_distance = current_total
                run_best_routes = [route1, route2]
                
        if run_best_distance < final_distance:
            final_distance = run_best_distance
            final_routes = run_best_routes
            
        progress_bar.progress((run + 1) / num_runs)
        status_text.text(f"⏳ ACO 尋路中... 目前進度: {int((run+1)/num_runs*100)}% (當前最優: {final_distance:.2f} km)")
        
    progress_bar.empty()
    status_text.empty()
    return final_distance, final_routes

# ==========================================
#  5. 主要顯示面板與主邏輯 (Main UI & Logic)
# ==========================================
if should_render:
    global_routes = []
    exec_time = 0.0
    final_distance = 0.0
    is_pure_map = False

    # 各方法論資料分流
    if selected_mode == "原始場站分布圖 (無路線)":
        is_pure_map = True

    elif selected_mode == "Gurobi 數學規劃精確解":
        exec_time = 0.047817
        final_distance = 143.16
        gurobi_route1_names = [
            "西屯福壽宮", "北區明德宮天聖堂", "北屯紫微宮", "潭子潭水亭觀音廟", 
            "社口萬興宮", "豐原慈濟宮", "東勢東聖宮", "大甲鎮瀾宮", 
            "清水紫雲巖", "梧棲浩天宮", "沙鹿玉皇殿", "龍井新庄永順宮", "大肚瑞安宮"
        ]
        gurobi_route2_names = [
            "南區醒修宮", "大里杙福興宮", "太平聖和宮", "中區順天宮輔順將軍廟"
        ]
        global_routes = [
            [locations.index(name) for name in gurobi_route1_names],
            [locations.index(name) for name in gurobi_route2_names]
        ]
        
    elif selected_mode == "mTSP 節省演算法 (Savings Algorithm)":
        exec_time = 0.034229
        final_distance = 144.89
        savings_route1_names = [
            "西屯福壽宮", "北屯紫微宮", "北區明德宮天聖堂", "中區順天宮輔順將軍廟"
        ]
        savings_route2_names = [
            "南區醒修宮", "大里杙福興宮", "太平聖和宮", "潭子潭水亭觀音廟",
            "社口萬興宮", "豐原慈濟宮", "東勢東聖宮", "大甲鎮瀾宮",
            "清水紫雲巖", "梧棲浩天宮", "沙鹿玉皇殿", "龍井新庄永順宮", "大肚瑞安宮"
        ]
        global_routes = [
            [locations.index(name) for name in savings_route1_names],
            [locations.index(name) for name in savings_route2_names]
        ]
        
    elif selected_mode == "mTSP 最近鄰居法 (Nearest Neighbor)":
        exec_time = 0.034012
        final_distance = 180.82
        nn_route1_names = [
            "南區醒修宮", "中區順天宮輔順將軍廟", "北區明德宮天聖堂", "西屯福壽宮"
        ]
        nn_route2_names = [
            "大里杙福興宮", "太平聖和宮", "潭子潭水亭觀音廟", "豐原慈濟宮",
            "社口萬興宮", "北屯紫微宮", "龍井新庄永順宮", "大肚瑞安宮",
            "沙鹿玉皇殿", "梧棲浩天宮", "清水紫雲巖", "大甲鎮瀾宮", "東勢東聖宮"
        ]
        global_routes = [
            [locations.index(name) for name in nn_route1_names],
            [locations.index(name) for name in nn_route2_names]
        ]

    else: 
        start_time = time.time()
        final_distance, aco_res = run_aco()
        global_routes = aco_res  
        exec_time = time.time() - start_time

    # 📊 頂部數據看板
    if not is_pure_map:
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="🎯 兩組車隊行駛總里程", value=f"{final_distance:.2f} 公里")
        with col2:
            st.metric(label="⏱️ 模式求解消耗時間", value=f"{exec_time:.5f} 秒")

    # 🗺️ 地圖區
    st.markdown("### 🗺️ 雙車隊空間路網軌跡圖")
    if is_pure_map:
        st.caption("🔴 紅色星星：總部出發點南屯萬和宮 | 🔵 藍色標記：其餘 17 間待參拜宮廟節點")
    else:
        st.caption("🔵 藍線：車隊 1 的參拜路線 | 🟢 綠線：車隊 2 的參拜路線 | 🔴 紅色星星：出發點南屯萬和宮")
    
    m = folium.Map(location=[24.2200, 120.6800], zoom_start=11, tiles="OpenStreetMap")
    
    for name, coord in coords_dict.items():
        if name == "南屯萬和宮":
            folium.Marker(location=coord, popup=name, icon=folium.Icon(color='red', icon='star')).add_to(m)
        else:
            folium.Marker(location=coord, popup=name, icon=folium.Icon(color='blue' if is_pure_map else 'lightblue', icon='info-sign')).add_to(m)
            
    if not is_pure_map:
        r1_nodes = [depot] + global_routes[0] + [depot]
        r1_coords = [coords_dict[locations[i]] for i in r1_nodes]
        folium.PolyLine(r1_coords, color='blue', weight=4, opacity=0.8, popup="車隊 1 路線").add_to(m)
        
        r2_nodes = [depot] + global_routes[1] + [depot]
        r2_coords = [coords_dict[locations[i]] for i in r2_nodes]
        folium.PolyLine(r2_coords, color='green', weight=4, opacity=0.8, popup="車隊 2 路線").add_to(m)
    
    st_folium(m, width=900, height=500, returned_objects=[], key=f"main_map_{selected_mode}")

    # 🕒 時刻表渲染（置於最下方）
    if not is_pure_map:
        st.markdown("---")
        st.markdown("### 🕒 兩組車隊詳細排班時刻表 (時間鏈)")
        
        for idx, r in enumerate(global_routes):
            full_route = [depot] + r + [depot]
            current_time = datetime.strptime("09:00", "%H:%M")
            route_dist = 0
            table_data = []
            
            for k in range(len(full_route)):
                loc_idx = full_route[k]
                loc_name = locations[loc_idx]
                
                if k == 0:
                    start_str = current_time.strftime('%H:%M')
                    table_data.append({
                        "停靠站點": loc_name, "抵達時間": "--", "停留時間": "--", "出發時間": start_str, "區間里程": "0.00 km"
                    })
                else:
                    prev_idx = full_route[k - 1]
                    leg_dist = dist_matrix[prev_idx][loc_idx]
                    route_dist += leg_dist
                    
                    travel_time_min = time_matrix[prev_idx][loc_idx]
                    current_time += timedelta(minutes=float(travel_time_min))
                    arr_str = current_time.strftime('%H:%M')
                    
                    if k == len(full_route) - 1:
                        table_data.append({
                            "停靠站點": loc_name, "抵達時間": arr_str, "停留時間": "--", "出發時間": "--", "區間里程": f"{leg_dist:.2f} km"
                        })
                    else:
                        dep_time = current_time + timedelta(minutes=30)
                        dep_str = dep_time.strftime('%H:%M')
                        table_data.append({
                            "停靠站點": loc_name, "抵達時間": arr_str, "停留時間": "30 分鐘", "出發時間": dep_str, "區間里程": f"{leg_dist:.2f} km"
                        })
                        current_time = dep_time
                        
            df_route = pd.DataFrame(table_data)
            st.subheader(f"📋 【車隊 {idx + 1} 時刻表】 (實際路網累加里程: {route_dist:.2f} 公里)")
            st.dataframe(df_route, use_container_width=True)