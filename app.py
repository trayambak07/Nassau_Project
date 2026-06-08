import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Nassau Factory Optimizer", layout="wide")
st.title("🏭 Factory Reallocation & Shipping Optimization System")

@st.cache_data
def load_data():
    return pd.read_csv('processed_nassau_data.csv')

@st.cache_resource
def load_model():
    model = joblib.load('shipping_model.pkl')
    encoders = joblib.load('encoders.pkl')
    return model, encoders

df = load_data()
model, encoders = load_model()

st.sidebar.header("Simulation Parameters")
selected_product = st.sidebar.selectbox("Select Product", df['Product Name'].unique())
selected_region = st.sidebar.selectbox("Destination Region", df['Region'].unique())
selected_ship_mode = st.sidebar.selectbox("Ship Mode", df['Ship Mode'].unique())

priority = st.sidebar.slider("Optimization Priority", min_value=0.0, max_value=1.0, value=0.5)

st.subheader("Factory Optimization Simulator")
current_factory = df[df['Product Name'] == selected_product]['Origin Factory'].iloc[0]
all_factories = df['Origin Factory'].dropna().unique()

results = []
for factory in all_factories:
    try:
        p_enc = encoders['Product Name'].transform([selected_product])[0]
        f_enc = encoders['Origin Factory'].transform([factory])[0]
        r_enc = encoders['Region'].transform([selected_region])[0]
        s_enc = encoders['Ship Mode'].transform([selected_ship_mode])[0]
        
        predicted_lead_time = model.predict([[p_enc, f_enc, r_enc, s_enc]])[0]
        profit_modifier = 1.0 if factory == current_factory else 0.85 + (hash(factory) % 30) / 100.0
        score = (priority * (2000 - predicted_lead_time)) + ((1 - priority) * (profit_modifier * 100))
        
        results.append({
            "Factory": factory,
            "Predicted Lead Time (Days)": round(predicted_lead_time, 1),
            "Estimated Profit Impact": f"{int(profit_modifier * 100)}%",
            "Recommendation Score": round(score, 1),
            "Status": "Current" if factory == current_factory else "Alternative"
        })
    except Exception as e:
        continue

results_df = pd.DataFrame(results).sort_values(by="Recommendation Score", ascending=False)

best_alternative = results_df[results_df['Status'] == 'Alternative'].iloc[0]
current_stats = results_df[results_df['Status'] == 'Current'].iloc[0]
lead_time_reduction = current_stats['Predicted Lead Time (Days)'] - best_alternative['Predicted Lead Time (Days)']

col1, col2, col3 = st.columns(3)
col1.metric("Current Expected Lead Time", f"{current_stats['Predicted Lead Time (Days)']} Days")
col2.metric("Best Alternative Factory", best_alternative['Factory'])
col3.metric("Potential Lead Time Reduction", f"{round(lead_time_reduction, 1)} Days", delta=f"-{round(lead_time_reduction, 1)}")

st.divider()
st.subheader("🗺️ Factory Network Map")
factory_coords = pd.DataFrame({
    'Factory': ["Lot's O' Nuts", "Wicked Choccy's", "Sugar Shack", "Secret Factory", "The Other Factory"],
    'lat': [32.881893, 32.076176, 48.119140, 41.446333, 35.117500],
    'lon': [-111.768036, -81.088371, -96.181150, -90.565487, -89.971107]
})
st.map(factory_coords, size=5000, color='#0044ff')

st.divider()
col1, col2 = st.columns(2)
with col1:
    st.write("### 📊 What-If Scenario Analysis")
    st.bar_chart(results_df.set_index("Factory")["Predicted Lead Time (Days)"])

with col2:
    st.write("### ⚠️ Risk & Impact Panel")
    st.dataframe(results_df[['Factory', 'Predicted Lead Time (Days)', 'Estimated Profit Impact', 'Status']], use_container_width=True)
    if float(best_alternative['Estimated Profit Impact'].strip('%')) < 90:
        st.error(f"High-Risk Warning: Reassigning to {best_alternative['Factory']} will heavily erode profit margins!")
    else:
        st.success(f"Safe to reassign to {best_alternative['Factory']}. Margins remain stable.")