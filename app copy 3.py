
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from mlxtend.frequent_patterns import apriori, association_rules
import plotly.graph_objects as go

st.set_page_config(layout="wide")
st.title("🚀 PortKart Logistics Dashboard")

df = pd.read_csv("dataset.csv")

# KPIs
col1,col2,col3,col4 = st.columns(4)
col1.metric("Customers", len(df))
col2.metric("Avg Spend", int(df["monthly_spend_value"].mean()))
col3.metric("Avg Cost", int(df["total_cost"].mean()))
col4.metric("Conversion %", f"{df['will_choose_portkart'].mean()*100:.1f}%")

tab1,tab2,tab3,tab4 = st.tabs(["Overview","Segments","Models","Strategy"])

# -------- OVERVIEW --------
with tab1:
    st.plotly_chart(px.histogram(df,x="industry",color="will_choose_portkart"),use_container_width=True)
    st.plotly_chart(px.scatter(df,x="distance_km",y="total_cost",color="will_choose_portkart"),use_container_width=True)

# -------- SEGMENTS --------
with tab2:
    X = pd.get_dummies(df.drop("will_choose_portkart",axis=1))
    kmeans = KMeans(n_clusters=3)
    df["cluster"] = kmeans.fit_predict(X)
    st.plotly_chart(px.scatter(df,x="monthly_spend_value",y="total_cost",color="cluster"),use_container_width=True)

# -------- MODELS --------
with tab3:
    X = pd.get_dummies(df.drop("will_choose_portkart",axis=1))
    y = df["will_choose_portkart"]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

    clf = RandomForestClassifier()
    clf.fit(X_train,y_train)
    preds = clf.predict(X_test)

    st.write("Accuracy:", accuracy_score(y_test,preds))
    st.write("Precision:", precision_score(y_test,preds))
    st.write("Recall:", recall_score(y_test,preds))
    st.write("F1:", f1_score(y_test,preds))

    probs = clf.predict_proba(X_test)[:,1]
    fpr,tpr,_ = roc_curve(y_test,probs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr,y=tpr,name="ROC"))
    st.plotly_chart(fig)

    # Regression
    reg = RandomForestRegressor()
    reg.fit(X_train, df.loc[X_train.index,"monthly_spend_value"])
    st.write("Sample Spend Prediction:", reg.predict(X_test)[:5])

    # Feature importance
    importances = clf.feature_importances_
    feat = pd.DataFrame({"feature":X.columns,"importance":importances}).sort_values(by="importance",ascending=False)
    st.plotly_chart(px.bar(feat.head(10),x="feature",y="importance"))

    # Association rules
    df_assoc = pd.get_dummies(df[["transport_mode","express_required","storage_required"]])
    frequent = apriori(df_assoc, min_support=0.1, use_colnames=True)
    rules = association_rules(frequent, metric="confidence", min_threshold=0.5)
    st.dataframe(rules[["antecedents","consequents","support","confidence","lift"]].head())

# -------- STRATEGY --------
with tab4:
    st.info("High delay + high cost → premium targeting")
    st.info("Low spend → discount bundling")
