import streamlit as st
import requests
import pandas as pd
from datetime import datetime

# Configuration
API_URL = "http://localhost:8000"

# Hardcoded list of (line_id, stop_id) pairs to track
TRACKED_STOPS = [
    ("A", "A12"),
    ("A", "A15"),
    ("A", "A18"),
    ("A", "A24"),
    ("A", "A28"),
    ("1", "101"),
    ("1", "103"),
    ("1", "104"),
    ("1", "106"),
    ("1", "107"),
    ("2", "201"),
    ("2", "204"),
    ("2", "205"),
    ("2", "206"),
    ("3", "301"),
    ("3", "302"),
    ("4", "401"),
    ("4", "402"),
    ("4", "405"),
    ("5", "501"),
    ("5", "502"),
    ("6", "601"),
    ("6", "602"),
    ("6", "603"),
    ("B", "B12"),
    ("B", "B15"),
    ("B", "B18"),
    ("C", "C12"),
    ("C", "C15"),
    ("D", "D12"),
    ("D", "D15"),
    ("E", "E12"),
    ("E", "E15"),
    ("F", "F12"),
    ("F", "F15"),
    ("G", "G12"),
    ("G", "G15"),
    ("J", "J12"),
    ("J", "J15"),
    ("L", "L12"),
    ("L", "L15"),
    ("M", "M12"),
    ("M", "M15"),
    ("N", "N12"),
    ("N", "N15"),
    ("Q", "Q12"),
    ("Q", "Q15"),
    ("R", "R12"),
    ("R", "R15"),
]


@st.cache_data(ttl=0)
def fetch_predictions():
    """Fetch predictions for all tracked stops from FastAPI."""
    results = []
    
    for line_id, stop_id in TRACKED_STOPS:
        try:
            response = requests.post(
                f"{API_URL}/predict",
                json={"line_id": line_id, "stop_id": stop_id},
                timeout=5
            )
            
            if response.status_code == 200:
                data = response.json()
                results.append({
                    "line_id": line_id,
                    "stop_id": stop_id,
                    "probability": data["probability"],
                    "label": data["label"],
                    "alerts_count": data["features"]["alerts_count"],
                    "trip_updates_count": data["features"]["trip_updates_count"],
                    "vehicle_positions_count": data["features"]["vehicle_positions_count"],
                    "alerts_sum_15m": data["features"]["alerts_sum_15m"],
                    "as_of": data["as_of"]
                })
            else:
                st.warning(f"Failed to fetch prediction for {line_id}/{stop_id}: {response.status_code}")
        except Exception as e:
            st.error(f"Error fetching prediction for {line_id}/{stop_id}: {str(e)}")
    
    return results


def main():
    st.set_page_config(page_title="NYC Subway Delay Risk Dashboard", layout="wide")
    
    st.title("NYC Subway Delay Risk Dashboard")
    st.markdown("Monitor delay risk predictions for tracked subway stops")
    
    # Sidebar controls
    with st.sidebar:
        st.header("Controls")
        
        # Refresh button
        if st.button("🔄 Refresh Predictions", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        
        st.divider()
        
        # Filter by line
        all_lines = sorted(set([line_id for line_id, _ in TRACKED_STOPS]))
        selected_line = st.selectbox(
            "Filter by Line",
            options=["All"] + all_lines,
            index=0
        )
        
        # Top N selector
        top_n = st.slider("Show Top N Risky Stops", min_value=5, max_value=50, value=10, step=5)
    
    # Fetch predictions
    with st.spinner("Fetching predictions..."):
        results = fetch_predictions()
    
    if not results:
        st.error("No predictions available. Please check API connection.")
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Filter by line if selected
    if selected_line != "All":
        df = df[df["line_id"] == selected_line]
    
    # Sort by probability descending
    df = df.sort_values("probability", ascending=False)
    
    # Show top N
    df_top = df.head(top_n).copy()
    
    # Format probability as percentage
    df_top["risk_probability"] = df_top["probability"].apply(lambda x: f"{x:.1%}")
    
    # Display summary
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Stops Tracked", len(TRACKED_STOPS))
    with col2:
        st.metric("Stops with Data", len(df))
    with col3:
        high_risk = len(df[df["probability"] > 0.5])
        st.metric("High Risk Stops", high_risk)
    with col4:
        avg_prob = df["probability"].mean()
        st.metric("Avg Risk Probability", f"{avg_prob:.1%}")
    
    st.divider()
    
    # Display top risky stops table
    st.subheader(f"Top {len(df_top)} Risky Stops")
    
    # Select columns to display
    display_cols = ["line_id", "stop_id", "risk_probability", "label", 
                    "alerts_count", "trip_updates_count", "vehicle_positions_count", 
                    "alerts_sum_15m", "as_of"]
    
    df_display = df_top[display_cols].copy()
    df_display.columns = ["Line", "Stop", "Risk %", "Alert", 
                          "Alerts", "Trip Updates", "Vehicle Positions", 
                          "Alerts (15m)", "Last Updated"]
    
    # Format label
    df_display["Alert"] = df_display["Alert"].apply(lambda x: "⚠️ Yes" if x == 1 else "✅ No")
    
    # Format timestamp
    df_display["Last Updated"] = pd.to_datetime(df_display["Last Updated"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    
    st.dataframe(df_display, use_container_width=True, hide_index=True)
    
    # Display full data if requested
    with st.expander("View All Predictions"):
        st.dataframe(df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

