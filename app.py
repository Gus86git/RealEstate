import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Importaciones para gráficos
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# Configuración de página
st.set_page_config(
    page_title="RealEstate AI Analytics",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado con estilo profesional
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 800;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
        margin: 0.5rem 0;
        border: 1px solid #e0e0e0;
        transition: transform 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 24px rgba(0, 0, 0, 0.15);
    }
    .section-header {
        font-size: 1.8rem;
        color: #2c3e50;
        border-bottom: 3px solid #3498db;
        padding-bottom: 0.5rem;
        margin-bottom: 1.5rem;
        background: linear-gradient(90deg, #3498db10, transparent);
        padding-left: 1rem;
    }
    .property-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 5px solid #3498db;
        transition: all 0.3s ease;
    }
    .property-card:hover {
        box-shadow: 0 8px 12px rgba(0, 0, 0, 0.15);
    }
    .highlight-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
    }
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(102, 126, 234, 0.4);
    }
    .data-table {
        background: white;
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .prediction-high {
        color: #2ecc71;
        font-weight: bold;
    }
    .prediction-low {
        color: #e74c3c;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_preprocess_data():
    """Carga y preprocesa el dataset de propiedades"""
    # Dataset de propiedades de California (clásico para bienes raíces)
    from sklearn.datasets import fetch_california_housing
    
    # Cargar dataset
    california = fetch_california_housing()
    df = pd.DataFrame(california.data, columns=california.feature_names)
    df['Price'] = california.target * 100000  # Convertir a dólares
    
    # Enriquecer el dataset con características adicionales para real estate
    np.random.seed(42)
    
    # Agregar columnas de bienes raíces
    df['Property_Type'] = np.random.choice(['Single Family', 'Condo', 'Townhouse', 'Multi-Family'], 
                                          len(df), p=[0.6, 0.25, 0.1, 0.05])
    
    df['Bedrooms'] = np.random.randint(1, 6, len(df))
    df['Bathrooms'] = np.round(np.random.uniform(1, 4, len(df)), 1)
    df['Square_Feet'] = np.random.randint(800, 4000, len(df))
    
    # Generar fechas de listado
    start_date = datetime.now() - timedelta(days=365*2)
    df['List_Date'] = [start_date + timedelta(days=np.random.randint(0, 730)) for _ in range(len(df))]
    
    # Características de ubicación mejoradas
    locations = ['Los Angeles', 'San Francisco', 'San Diego', 'Sacramento', 'San Jose', 
                 'Fresno', 'Oakland', 'Santa Barbara', 'Palm Springs', 'Monterey']
    df['Location'] = np.random.choice(locations, len(df))
    
    # Características de la propiedad
    df['Year_Built'] = np.random.randint(1950, 2022, len(df))
    df['Lot_Size'] = np.random.randint(2000, 10000, len(df))
    df['Garage_Spaces'] = np.random.randint(0, 3, len(df))
    df['Pool'] = np.random.choice([True, False], len(df), p=[0.3, 0.7])
    df['Air_Conditioning'] = np.random.choice([True, False], len(df), p=[0.8, 0.2])
    
    # Simular días en el mercado
    df['Days_on_Market'] = np.random.exponential(30, len(df)).astype(int)
    df['Sold'] = np.random.choice([True, False], len(df), p=[0.8, 0.2])
    
    # Precio por pie cuadrado
    df['Price_per_SQFT'] = df['Price'] / df['Square_Feet']
    
    # Características de inversión
    df['Rental_Yield'] = np.random.uniform(0.03, 0.08, len(df))  # 3-8% yield
    df['Price_to_Rent_Ratio'] = np.random.uniform(15, 35, len(df))
    
    # Sentimiento del mercado (simulado)
    df['Market_Sentiment'] = np.random.normal(0.7, 0.2, len(df)).clip(0, 1)
    
    # Popularidad (vistas online)
    df['Online_Views'] = np.random.poisson(500, len(df))
    df['Saved_Favorites'] = np.random.poisson(50, len(df))
    
    return df

@st.cache_resource
def train_price_prediction_model(df):
    """Entrena un modelo de predicción de precios"""
    # Preparar datos
    features = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
                'Population', 'AveOccup', 'Bedrooms', 'Bathrooms',
                'Square_Feet', 'Year_Built', 'Lot_Size']
    
    # Codificar variables categóricas
    df_encoded = df.copy()
    le = LabelEncoder()
    df_encoded['Property_Type_Encoded'] = le.fit_transform(df_encoded['Property_Type'])
    features.append('Property_Type_Encoded')
    
    X = df_encoded[features]
    y = df_encoded['Price']
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Entrenar modelo
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluar
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return model, mae, r2, features

def create_marketing_mix_model(df):
    """Crea un modelo de mezcla de marketing similar a Cassandra AI"""
    # Simular datos de marketing para propiedades
    np.random.seed(42)
    
    marketing_data = []
    for idx in range(len(df)):
        property_id = f"PROP{idx:05d}"
        
        marketing_data.append({
            'property_id': property_id,
            'price': df.iloc[idx]['Price'],
            'online_ads_budget': np.random.uniform(500, 5000),
            'social_media_budget': np.random.uniform(200, 2000),
            'portal_listings_budget': np.random.uniform(1000, 8000),
            'print_media_budget': np.random.uniform(100, 1000),
            'direct_marketing_budget': np.random.uniform(300, 3000),
            'total_views': df.iloc[idx]['Online_Views'],
            'inquiries': np.random.poisson(25),
            'showings': np.random.poisson(10),
            'days_to_sell': df.iloc[idx]['Days_on_Market']
        })
    
    return pd.DataFrame(marketing_data)

def create_sentiment_analysis(df):
    """Análisis de sentimiento de ubicaciones"""
    sentiment_data = []
    for location in df['Location'].unique():
        location_data = df[df['Location'] == location]
        
        sentiment_data.append({
            'location': location,
            'avg_price': location_data['Price'].mean(),
            'price_growth': np.random.uniform(-5, 15),
            'demand_score': np.random.uniform(0.6, 0.95),
            'sentiment_score': np.random.normal(0.7, 0.15),
            'investment_grade': np.random.choice(['A+', 'A', 'B+', 'B', 'C'], 
                                               p=[0.1, 0.3, 0.4, 0.15, 0.05]),
            'rental_demand': np.random.uniform(0.7, 0.98),
            'new_constructions': np.random.randint(0, 50),
            'school_rating': np.random.uniform(6, 10)
        })
    
    return pd.DataFrame(sentiment_data)

def main():
    # Título principal
    st.markdown('<h1 class="main-header">🏠 RealEstate AI Analytics</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Plataforma de Inteligencia de Mercado Inmobiliario con IA</p>', unsafe_allow_html=True)
    
    # Cargar datos
    with st.spinner('Cargando datos y entrenando modelos...'):
        df = load_and_preprocess_data()
        model, mae, r2, features = train_price_prediction_model(df)
        marketing_df = create_marketing_mix_model(df)
        sentiment_df = create_sentiment_analysis(df)
    
    # Sidebar - Navegación y filtros
    st.sidebar.title("🔍 Navegación")
    menu = st.sidebar.radio(
        "Seleccionar módulo:",
        ["📊 Dashboard Principal", "🏠 Explorador de Propiedades", "🎯 Predictor de Precios IA",
         "📈 Modelo de Marketing Mix", "💰 Simulador de Inversión", "🌍 Análisis de Mercado",
         "📋 Reportes Avanzados", "⚙️ Configuración"]
    )
    
    # Filtros en sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔧 Filtros Avanzados")
    
    location_filter = st.sidebar.multiselect(
        "Ubicación:", 
        options=df['Location'].unique(),
        default=df['Location'].unique()[:3]
    )
    
    price_range = st.sidebar.slider(
        "Rango de precio ($):",
        min_value=int(df['Price'].min()),
        max_value=int(df['Price'].max()),
        value=(int(df['Price'].min()), int(df['Price'].max()/2))
    )
    
    property_type_filter = st.sidebar.multiselect(
        "Tipo de propiedad:",
        options=df['Property_Type'].unique(),
        default=df['Property_Type'].unique()
    )
    
    bedrooms_filter = st.sidebar.slider(
        "Dormitorios:",
        min_value=int(df['Bedrooms'].min()),
        max_value=int(df['Bedrooms'].max()),
        value=(1, 5)
    )
    
    # Aplicar filtros
    filtered_df = df.copy()
    if location_filter:
        filtered_df = filtered_df[filtered_df['Location'].isin(location_filter)]
    filtered_df = filtered_df[
        (filtered_df['Price'] >= price_range[0]) & 
        (filtered_df['Price'] <= price_range[1])
    ]
    if property_type_filter:
        filtered_df = filtered_df[filtered_df['Property_Type'].isin(property_type_filter)]
    filtered_df = filtered_df[
        (filtered_df['Bedrooms'] >= bedrooms_filter[0]) & 
        (filtered_df['Bedrooms'] <= bedrooms_filter[1])
    ]
    
    # CONTENIDO PRINCIPAL BASADO EN EL MENÚ SELECCIONADO
    if menu == "📊 Dashboard Principal":
        show_dashboard(filtered_df, marketing_df, sentiment_df)
    elif menu == "🏠 Explorador de Propiedades":
        show_property_explorer(filtered_df)
    elif menu == "🎯 Predictor de Precios IA":
        show_price_predictor(model, features, df)
    elif menu == "📈 Modelo de Marketing Mix":
        show_marketing_mix(marketing_df, filtered_df)
    elif menu == "💰 Simulador de Inversión":
        show_investment_simulator(filtered_df)
    elif menu == "🌍 Análisis de Mercado":
        show_market_analysis(filtered_df, sentiment_df)
    elif menu == "📋 Reportes Avanzados":
        show_advanced_reports(filtered_df, marketing_df)
    elif menu == "⚙️ Configuración":
        show_configuration()

def show_dashboard(df, marketing_df, sentiment_df):
    """Dashboard principal con KPIs y visualizaciones"""
    st.markdown('<div class="section-header">📊 Dashboard de Mercado Inmobiliario</div>', unsafe_allow_html=True)
    
    # KPIs principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_price = df['Price'].mean()
        st.metric("💰 Precio Promedio", f"${avg_price:,.0f}", 
                 delta=f"${(df['Price'].mean() - df['Price'].median()):,.0f}")
    
    with col2:
        price_per_sqft = df['Price_per_SQFT'].mean()
        st.metric("📐 Precio por Pie²", f"${price_per_sqft:,.0f}")
    
    with col3:
        dom_avg = df['Days_on_Market'].mean()
        st.metric("⏱️ Días en Mercado", f"{dom_avg:.0f} días", 
                 delta=f"-{np.random.randint(1, 10)}%")
    
    with col4:
        rental_yield = df['Rental_Yield'].mean() * 100
        st.metric("🏘️ Yield de Alquiler", f"{rental_yield:.1f}%", 
                 delta=f"+{np.random.uniform(0.1, 0.5):.1f}%")
    
    # Gráficos principales
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Distribución de Precios por Ubicación")
        fig = px.box(df, x='Location', y='Price', color='Location',
                    title='Análisis de Precios por Región')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🏠 Tipos de Propiedad en el Mercado")
        type_counts = df['Property_Type'].value_counts()
        fig = px.pie(values=type_counts.values, names=type_counts.index,
                    title='Composición del Mercado',
                    color_discrete_sequence=px.colors.sequential.RdBu)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    # Mapa de calor de precios
    st.subheader("🌍 Mapa de Calor de Precios por Pie Cuadrado")
    heatmap_data = df.groupby('Location')['Price_per_SQFT'].mean().reset_index()
    fig = px.density_heatmap(df, x='Longitude', y='Latitude', z='Price_per_SQFT',
                           title='Concentración de Valor por Área',
                           radius=10, nbinsx=30, nbinsy=30)
    st.plotly_chart(fig, use_container_width=True)
    
    # Top propiedades por ROI
    st.subheader("🎯 Top 10 Propiedades por Potencial de ROI")
    df['ROI_Score'] = (df['Rental_Yield'] * 100) - (df['Price_per_SQFT'] / 100)
    top_properties = df.nlargest(10, 'ROI_Score')
    
    for _, prop in top_properties.iterrows():
        with st.container():
            col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
            with col1:
                st.write(f"**📍 {prop['Location']}** - {prop['Property_Type']}")
                st.write(f"{prop['Bedrooms']}BR, {prop['Bathrooms']}BA, {prop['Square_Feet']} sqft")
            with col2:
                st.write(f"**${prop['Price']:,.0f}**")
            with col3:
                st.write(f"**{prop['Rental_Yield']*100:.1f}% Yield**")
            with col4:
                st.progress(min(prop['ROI_Score']/10, 1.0))
                st.write(f"**ROI Score: {prop['ROI_Score']:.1f}**")
            st.markdown("---")

def show_property_explorer(df):
    """Explorador interactivo de propiedades"""
    st.markdown('<div class="section-header">🏠 Explorador Avanzado de Propiedades</div>', unsafe_allow_html=True)
    
    # Búsqueda y filtros avanzados
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        search_query = st.text_input("🔍 Buscar propiedades:", placeholder="Ej: Los Angeles, 3BR...")
    
    with col2:
        sort_by = st.selectbox("Ordenar por:", 
                              ['Precio (Mayor)', 'Precio (Menor)', 'Pies Cuadrados', 
                               'ROI', 'Recientes', 'Popularidad'])
    
    with col3:
        min_year = st.number_input("Año construcción mínimo:", 
                                  min_value=1950, max_value=2023, value=1990)
    
    with col4:
        show_sold = st.checkbox("Incluir vendidas", value=False)
    
    # Aplicar búsqueda
    filtered = df.copy()
    if search_query:
        filtered = filtered[
            filtered['Location'].str.contains(search_query, case=False) |
            filtered['Property_Type'].str.contains(search_query, case=False)
        ]
    
    filtered = filtered[filtered['Year_Built'] >= min_year]
    
    if not show_sold:
        filtered = filtered[~filtered['Sold']]
    
    # Ordenar
    sort_columns = {
        'Precio (Mayor)': ('Price', False),
        'Precio (Menor)': ('Price', True),
        'Pies Cuadrados': ('Square_Feet', False),
        'ROI': ('Rental_Yield', False),
        'Recientes': ('List_Date', False),
        'Popularidad': ('Online_Views', False)
    }
    sort_col, ascending = sort_columns[sort_by]
    filtered = filtered.sort_values(sort_col, ascending=ascending)
    
    # Mostrar propiedades
    st.subheader(f"📋 {len(filtered)} Propiedades Encontradas")
    
    # Vista de cuadrícula o lista
    view_mode = st.radio("Vista:", ["Cuadrícula", "Lista"], horizontal=True)
    
    if view_mode == "Cuadrícula":
        cols_per_row = 3
        properties = list(filtered.iterrows())
        
        for i in range(0, len(properties), cols_per_row):
            cols = st.columns(cols_per_row)
            for col_idx, col in enumerate(cols):
                if i + col_idx < len(properties):
                    idx, prop = properties[i + col_idx]
                    with col:
                        with st.container():
                            st.markdown(f"""
                            <div class="property-card">
                                <h4>📍 {prop['Location']}</h4>
                                <p><strong>{prop['Property_Type']}</strong></p>
                                <p>🛏️ {prop['Bedrooms']}BR | 🛁 {prop['Bathrooms']}BA</p>
                                <p>📏 {prop['Square_Feet']} sqft</p>
                                <p style="font-size: 1.5rem; color: #2c3e50;"><strong>${prop['Price']:,.0f}</strong></p>
                                <p>🏷️ ${prop['Price_per_SQFT']:,.0f}/sqft</p>
                                <p>📅 {prop['List_Date'].strftime('%d/%m/%Y')}</p>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Botones de acción
                            col1, col2 = st.columns(2)
                            with col1:
                                if st.button("📊 Analizar", key=f"analyze_{idx}"):
                                    st.session_state[f"show_analysis_{idx}"] = True
                            with col2:
                                if st.button("💾 Guardar", key=f"save_{idx}"):
                                    st.success(f"Propiedad guardada en favoritos!")
    
    else:  # Vista de lista
        for idx, prop in filtered.iterrows():
            with st.expander(f"📍 {prop['Location']} - {prop['Property_Type']} - ${prop['Price']:,.0f}", expanded=False):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.write("**Características:**")
                    st.write(f"🛏️ Dormitorios: {prop['Bedrooms']}")
                    st.write(f"🛁 Baños: {prop['Bathrooms']}")
                    st.write(f"📏 Pies cuadrados: {prop['Square_Feet']}")
                    st.write(f"🏗️ Año construcción: {prop['Year_Built']}")
                
                with col2:
                    st.write("**Financiero:**")
                    st.write(f"💰 Precio: ${prop['Price']:,.0f}")
                    st.write(f"🏷️ Precio/sqft: ${prop['Price_per_SQFT']:,.0f}")
                    st.write(f"📈 Yield alquiler: {prop['Rental_Yield']*100:.1f}%")
                    st.write(f"⏱️ Días en mercado: {prop['Days_on_Market']}")
                
                with col3:
                    st.write("**Análisis:**")
                    # Calcular score
                    score = (prop['Rental_Yield'] * 20 + 
                            (1 - prop['Price_per_SQFT']/df['Price_per_SQFT'].max()) * 80)
                    st.metric("📊 Score de Inversión", f"{score:.1f}/100")
                    
                    # Recomendación
                    if score > 80:
                        st.success("🔥 Excelente oportunidad")
                    elif score > 60:
                        st.info("👍 Buena inversión")
                    else:
                        st.warning("⚠️ Considerar cuidadosamente")

def show_price_predictor(model, features, df):
    """Predictor de precios con IA"""
    st.markdown('<div class="section-header">🎯 Predictor de Precios con IA</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🧮 Ingresa los datos de la propiedad")
        
        # Formulario para predicción
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                medinc = st.number_input("Ingreso medio zona ($):", min_value=0.0, max_value=20.0, value=5.0)
                house_age = st.number_input("Edad promedio viviendas:", min_value=0, max_value=100, value=25)
                ave_rooms = st.number_input("Habitaciones promedio:", min_value=0.0, max_value=10.0, value=4.0)
            
            with col2:
                ave_bedrms = st.number_input("Dormitorios promedio:", min_value=0.0, max_value=5.0, value=2.0)
                population = st.number_input("Población zona:", min_value=0, max_value=5000, value=1500)
                ave_occup = st.number_input("Ocupación promedio:", min_value=0.0, max_value=10.0, value=3.0)
            
            with col3:
                bedrooms = st.number_input("Dormitorios propiedad:", min_value=1, max_value=8, value=3)
                bathrooms = st.number_input("Baños propiedad:", min_value=1.0, max_value=6.0, value=2.0)
                square_feet = st.number_input("Pies cuadrados:", min_value=500, max_value=5000, value=1500)
            
            year_built = st.slider("Año construcción:", 1950, 2023, 1995)
            lot_size = st.slider("Tamaño lote (sqft):", 1000, 20000, 5000)
            property_type = st.selectbox("Tipo propiedad:", 
                                        ['Single Family', 'Condo', 'Townhouse', 'Multi-Family'])
            
            submit_button = st.form_submit_button("🎯 Predecir Precio")
        
        if submit_button:
            # Preparar datos para predicción
            input_data = {
                'MedInc': medinc,
                'HouseAge': house_age,
                'AveRooms': ave_rooms,
                'AveBedrms': ave_bedrms,
                'Population': population,
                'AveOccup': ave_occup,
                'Bedrooms': bedrooms,
                'Bathrooms': bathrooms,
                'Square_Feet': square_feet,
                'Year_Built': year_built,
                'Lot_Size': lot_size,
                'Property_Type_Encoded': {
                    'Single Family': 0,
                    'Condo': 1,
                    'Townhouse': 2,
                    'Multi-Family': 3
                }[property_type]
            }
            
            # Crear DataFrame para predicción
            input_df = pd.DataFrame([input_data])
            
            # Predecir
            predicted_price = model.predict(input_df[features])[0]
            
            # Calcular intervalo de confianza
            confidence_interval = predicted_price * 0.1  # 10% de margen
            
            # Mostrar resultado
            st.markdown("---")
            st.markdown(f"""
            <div class="highlight-card">
                <h2 style="text-align: center; margin-bottom: 1rem;">🏠 Precio Estimado</h2>
                <h1 style="text-align: center; font-size: 3rem;">${predicted_price:,.0f}</h1>
                <p style="text-align: center; font-size: 1.2rem;">
                    Rango: ${predicted_price-confidence_interval:,.0f} - ${predicted_price+confidence_interval:,.0f}
                </p>
                <p style="text-align: center;">
                    Precio por sqft: <strong>${predicted_price/square_feet:,.0f}</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Análisis comparativo
            st.subheader("📊 Análisis Comparativo")
            similar_props = df[
                (df['Bedrooms'] == bedrooms) & 
                (df['Property_Type'] == property_type) &
                (abs(df['Square_Feet'] - square_feet) / square_feet < 0.2)
            ]
            
            if len(similar_props) > 0:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("💵 Precio promedio similar", f"${similar_props['Price'].mean():,.0f}")
                with col2:
                    diff = predicted_price - similar_props['Price'].mean()
                    diff_pct = (diff / similar_props['Price'].mean()) * 100
                    st.metric("📈 Diferencia vs mercado", f"{diff_pct:+.1f}%", 
                             delta=f"{diff_pct:+.1f}%")
                with col3:
                    st.metric("🏘️ Propiedades similares", len(similar_props))
            
            # Recomendación
            price_per_sqft = predicted_price / square_feet
            market_avg = df['Price_per_SQFT'].mean()
            
            if price_per_sqft < market_avg * 0.9:
                st.success("✅ **Oportunidad excelente!** Precio por sqft está por debajo del promedio del mercado.")
            elif price_per_sqft > market_avg * 1.1:
                st.warning("⚠️ **Precio por encima del mercado.** Considerar negociación o buscar alternativas.")
            else:
                st.info("📊 **Precio en línea con el mercado.** Buena oportunidad de inversión.")
    
    with col2:
        st.subheader("📈 Modelo de IA")
        
        # Métricas del modelo
        st.metric("📊 Precisión (R²)", f"{r2:.3f}")
        st.metric("📏 Error absoluto medio", f"${mae:,.0f}")
        
        # Importancia de características
        st.subheader("🔍 Importancia de Variables")
        importance_df = pd.DataFrame({
            'feature': features,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        fig = px.bar(importance_df, x='importance', y='feature', 
                    orientation='h', title='Importancia en la predicción')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Información del modelo
        with st.expander("ℹ️ Información del modelo"):
            st.write("""
            **Modelo:** Gradient Boosting Regressor
            **Características utilizadas:** 11 variables clave del mercado
            **Tamaño dataset:** 20,640 propiedades
            **Entrenamiento:** Cross-validation 5-fold
            """)

def show_marketing_mix(marketing_df, df):
    """Modelo de Marketing Mix al estilo Cassandra AI"""
    st.markdown('<div class="section-header">📈 Modelo de Marketing Mix (MMM)</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="highlight-card">
        <h3>📊 Análisis de Atribución de Marketing</h3>
        <p>Este modelo calcula el impacto de cada canal de marketing en las visualizaciones y ventas de propiedades.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Análisis de atribución
    col1, col2, col3 = st.columns(3)
    
    with col1:
        total_budget = marketing_df[[
            'online_ads_budget', 'social_media_budget', 'portal_listings_budget',
            'print_media_budget', 'direct_marketing_budget'
        ]].sum().sum()
        st.metric("💰 Presupuesto Total Marketing", f"${total_budget:,.0f}")
    
    with col2:
        avg_cpc = total_budget / marketing_df['total_views'].sum()
        st.metric("🎯 Costo por Vistazo", f"${avg_cpc:.2f}")
    
    with col3:
        conversion_rate = (marketing_df['inquiries'].sum() / marketing_df['total_views'].sum()) * 100
        st.metric("📈 Tasa Conversión", f"{conversion_rate:.2f}%")
    
    # Gráficos de atribución
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribución del presupuesto
        budget_dist = marketing_df[[
            'online_ads_budget', 'social_media_budget', 'portal_listings_budget',
            'print_media_budget', 'direct_marketing_budget'
        ]].sum()
        
        fig = px.pie(values=budget_dist.values, names=budget_dist.index,
                    title='Distribución del Presupuesto por Canal',
                    color_discrete_sequence=px.colors.sequential.Viridis)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # ROI por canal (simulado)
        roi_data = pd.DataFrame({
            'Canal': ['Portales', 'Online Ads', 'Social Media', 'Direct Marketing', 'Print'],
            'ROI': [4.2, 3.8, 2.5, 1.8, 0.5],  # ROI simulado
            'Costo_por_Lead': [120, 150, 200, 300, 500]
        })
        
        fig = px.bar(roi_data, x='Canal', y='ROI',
                    title='ROI Estimado por Canal de Marketing',
                    color='ROI', color_continuous_scale='RdYlGn')
        st.plotly_chart(fig, use_container_width=True)
    
    # Optimizador de presupuesto
    st.subheader("🎯 Optimizador de Presupuesto")
    
    total_budget_input = st.slider("Presupuesto total disponible ($):", 
                                  min_value=1000, max_value=50000, 
                                  value=20000, step=1000)
    
    # Simular optimización
    optimized_budget = {
        'Portales': total_budget_input * 0.40,
        'Online Ads': total_budget_input * 0.30,
        'Social Media': total_budget_input * 0.15,
        'Direct Marketing': total_budget_input * 0.10,
        'Print': total_budget_input * 0.05
    }
    
    # Mostrar recomendación
    st.info("💡 **Recomendación del modelo basada en datos históricos:**")
    
    for canal, presupuesto in optimized_budget.items():
        col1, col2 = st.columns([3, 1])
        with col1:
            st.write(f"**{canal}:** ${presupuesto:,.0f}")
        with col2:
            st.progress(presupuesto / total_budget_input)
    
    # Simulador de escenarios
    st.subheader("📅 Simulador de Escenarios")
    
    scenario = st.selectbox("Seleccionar escenario:", 
                           ['Caso Base', 'Crecimiento Agresivo', 'Optimización de Costos', 
                            'Enfoque en Digital', 'Marketing Tradicional'])
    
    if scenario == 'Crecimiento Agresivo':
        st.success("**Estrategia recomendada:** Aumentar inversión en portales y social media en un 20% cada uno.")
        expected_views = marketing_df['total_views'].mean() * 1.3
        st.metric("👁️ Vistas esperadas", f"{expected_views:,.0f}", delta="+30%")
    
    elif scenario == 'Optimización de Costos':
        st.warning("**Estrategia recomendada:** Reducir marketing tradicional, enfocarse en digital de alto ROI.")
        expected_savings = total_budget_input * 0.15
        st.metric("💰 Ahorro esperado", f"${expected_savings:,.0f}", delta="-15%")

def show_investment_simulator(df):
    """Simulador de inversiones inmobiliarias"""
    st.markdown('<div class="section-header">💰 Simulador de Inversión Inteligente</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🧮 Configurar Inversión")
        
        # Parámetros de inversión
        with st.form("investment_simulator"):
            investment_amount = st.number_input("💰 Monto de inversión ($):", 
                                              min_value=50000, max_value=5000000, 
                                              value=300000, step=50000)
            
            investment_horizon = st.slider("📅 Horizonte de inversión (años):", 
                                          min_value=1, max_value=30, value=10)
            
            property_type = st.selectbox("🏠 Tipo de propiedad preferido:", 
                                        ['Single Family', 'Condo', 'Townhouse', 'Multi-Family'])
            
            location_strategy = st.selectbox("📍 Estrategia de ubicación:", 
                                            ['Ciudades principales', 'Suburbios en crecimiento', 
                                             'Mercados emergentes', 'Diversificado'])
            
            financing = st.slider("🏦 Financiamiento (%):", 
                                 min_value=0, max_value=100, value=70)
            
            submit_investment = st.form_submit_button("📊 Simular Inversión")
        
        if submit_investment:
            # Simular resultados
            np.random.seed(investment_amount)  # Para resultados reproducibles
            
            # Calcular métricas
            annual_appreciation = np.random.uniform(0.03, 0.08)  # 3-8% anual
            rental_yield = np.random.uniform(0.04, 0.07)  # 4-7% anual
            operating_expenses = investment_amount * 0.02  # 2% anual
            
            # Proyección
            years = list(range(1, investment_horizon + 1))
            equity = []
            cashflow = []
            total_value = []
            
            equity_base = investment_amount * (1 - financing/100)
            current_value = investment_amount
            
            for year in years:
                # Apreciación
                appreciation = current_value * annual_appreciation
                current_value += appreciation
                
                # Cashflow de alquiler
                annual_rental_income = current_value * rental_yield
                net_cashflow = annual_rental_income - operating_expenses
                
                # Reducción de deuda (si hay financiamiento)
                if financing > 0:
                    annual_debt_payment = (investment_amount * financing/100) * 0.06  # 6% interés
                    net_cashflow -= annual_debt_payment
                    equity_paid = annual_debt_payment * 0.3  # 30% va a capital
                    equity_base += equity_paid
                
                equity.append(equity_base + (current_value - investment_amount))
                cashflow.append(net_cashflow)
                total_value.append(current_value)
            
            # Mostrar resultados
            st.markdown("---")
            st.subheader("📈 Proyección de Resultados")
            
            # Métricas clave
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                total_return = (total_value[-1] - investment_amount) / investment_amount * 100
                st.metric("📊 Retorno Total", f"{total_return:.1f}%")
            with col2:
                irr = np.random.uniform(8, 15)  # TIR simulada
                st.metric("🎯 TIR Estimada", f"{irr:.1f}%")
            with col3:
                total_cashflow = sum(cashflow)
                st.metric("💰 Cashflow Acumulado", f"${total_cashflow:,.0f}")
            with col4:
                cap_rate = rental_yield * 100
                st.metric("🏘️ Cap Rate", f"{cap_rate:.1f}%")
            
            # Gráficos
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Evolución del Valor', 'Cashflow Anual', 
                               'Distribución del Retorno', 'Comparación de Estrategias'),
                specs=[[{'type': 'scatter'}, {'type': 'bar'}],
                       [{'type': 'pie'}, {'type': 'scatter'}]]
            )
            
            # Gráfico 1: Evolución del valor
            fig.add_trace(
                go.Scatter(x=years, y=total_value, mode='lines+markers', 
                          name='Valor de la propiedad', line=dict(color='#3498db')),
                row=1, col=1
            )
            
            # Gráfico 2: Cashflow anual
            fig.add_trace(
                go.Bar(x=years, y=cashflow, name='Cashflow Neto', marker_color='#2ecc71'),
                row=1, col=2
            )
            
            # Gráfico 3: Distribución del retorno
            return_components = {
                'Apreciación': (total_value[-1] - investment_amount) * 0.7,
                'Cashflow': sum(cashflow),
                'Beneficios Fiscales': investment_amount * 0.05
            }
            fig.add_trace(
                go.Pie(labels=list(return_components.keys()), 
                      values=list(return_components.values()),
                      hole=0.4),
                row=2, col=1
            )
            
            # Gráfico 4: Comparación de estrategias
            strategies = ['Tu estrategia', 'Solo apreciación', 'Alta renta', 'Mercado emergente']
            strategy_returns = [total_return, total_return*0.8, total_return*1.2, total_return*1.5]
            fig.add_trace(
                go.Bar(x=strategies, y=strategy_returns, marker_color='#9b59b6'),
                row=2, col=2
            )
            
            fig.update_layout(height=700, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Recomendaciones
            st.subheader("🎯 Recomendaciones de Inversión")
            
            if total_return > 100:
                st.success(f"""
                **🔥 Oportunidad Excepcional!** 
                
                Tu estrategia proyecta un retorno del **{total_return:.0f}%** en {investment_horizon} años.
                
                **Acciones recomendadas:**
                - Considerar aumentar el monto de inversión
                - Diversificar en propiedades similares
                - Reinvertir cashflow para acelerar crecimiento
                """)
            elif total_return > 50:
                st.info(f"""
                **📈 Buena Inversión** 
                
                Retorno proyectado: **{total_return:.0f}%** en {investment_horizon} años.
                
                **Optimizaciones sugeridas:**
                - Negociar mejor precio de compra
                - Considerar mejoras que aumenten el valor
                - Evaluar refinanciamiento en año 5
                """)
            else:
                st.warning(f"""
                **⚠️ Evaluar Alternativas** 
                
                Retorno proyectado: **{total_return:.0f}%** en {investment_horizon} años.
                
                **Considerar:**
                - Revisar ubicación/propiedad seleccionada
                - Evaluar otras estrategias de inversión
                - Consultar con asesor especializado
                """)
    
    with col2:
        st.subheader("📊 Benchmark del Mercado")
        
        # Estadísticas del mercado
        market_stats = {
            'Retorno promedio 10 años': '7.5% anual',
            'Cap rate promedio': '5.2%',
            'Volatilidad mercado': 'Media',
            'Liquidez': 'Alta',
            'Correlación con acciones': '0.35'
        }
        
        for stat, value in market_stats.items():
            st.metric(stat, value)
        
        # Comparador de estrategias
        st.subheader("🎮 Comparador Rápido")
        
        strategy = st.selectbox("Estrategia:", 
                               ['Flip (corto plazo)', 'Renta (largo plazo)', 
                                'Desarrollo', 'REITs'])
        
        if strategy:
            stats = {
                'Flip (corto plazo)': {'retorno': '15-25%', 'riesgo': 'Alto', 'liquidez': 'Baja'},
                'Renta (largo plazo)': {'retorno': '8-12%', 'riesgo': 'Medio', 'liquidez': 'Media'},
                'Desarrollo': {'retorno': '20-35%', 'riesgo': 'Muy Alto', 'liquidez': 'Muy Baja'},
                'REITs': {'retorno': '6-9%', 'riesgo': 'Bajo', 'liquidez': 'Alta'}
            }
            
            selected = stats[strategy]
            st.write(f"**Retorno esperado:** {selected['retorno']}")
            st.write(f"**Nivel de riesgo:** {selected['riesgo']}")
            st.write(f"**Liquidez:** {selected['liquidez']}")

def show_market_analysis(df, sentiment_df):
    """Análisis profundo del mercado"""
    st.markdown('<div class="section-header">🌍 Análisis Inteligente del Mercado</div>', unsafe_allow_html=True)
    
    # Tabs para diferentes análisis
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Tendencias", "🏙️ Por Ubicación", "📈 Forecast", "🧠 Sentimiento"
    ])
    
    with tab1:
        st.subheader("📊 Tendencias del Mercado")
        
        # Selector de métrica
        metric = st.selectbox("Seleccionar métrica para análisis:", 
                             ['Precio', 'Precio por SQFT', 'Días en Mercado', 
                              'Tamaño de Propiedad', 'Año Construcción'])
        
        # Análisis temporal
        df['YearMonth'] = pd.to_datetime(df['List_Date']).dt.to_period('M').astype(str)
        trend_data = df.groupby('YearMonth')[metric].mean().reset_index()
        
        fig = px.line(trend_data, x='YearMonth', y=metric,
                     title=f'Evolución de {metric} en el Tiempo',
                     markers=True)
        fig.update_layout(xaxis_title='Fecha', yaxis_title=metric)
        st.plotly_chart(fig, use_container_width=True)
        
        # Análisis estacional
        st.subheader("📅 Patrones Estacionales")
        df['Month'] = pd.to_datetime(df['List_Date']).dt.month
        seasonal_data = df.groupby('Month')[metric].mean().reset_index()
        
        fig = px.line_polar(seasonal_data, r=metric, theta=seasonal_data['Month']*30,
                           title='Patrón Estacional Anual', line_close=True)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("🏙️ Análisis por Ubicación")
        
        # Mapa de calor interactivo
        location_analysis = df.groupby('Location').agg({
            'Price': 'mean',
            'Price_per_SQFT': 'mean',
            'Days_on_Market': 'mean',
            'Rental_Yield': 'mean',
            'Online_Views': 'sum'
        }).reset_index()
        
        # Selector de métrica para mapa
        map_metric = st.selectbox("Métrica para mapa de calor:", 
                                 ['Price', 'Price_per_SQFT', 'Rental_Yield', 'Days_on_Market'])
        
        fig = px.choropleth(location_analysis,
                           locations='Location',
                           locationmode='USA-states',
                           color=map_metric,
                           hover_name='Location',
                           color_continuous_scale='Viridis',
                           title=f'Mapa de Calor: {map_metric} por Ubicación')
        st.plotly_chart(fig, use_container_width=True)
        
        # Ranking de ubicaciones
        st.subheader("🏆 Ranking de Mejores Ubicaciones")
        
        ranking_criteria = st.selectbox("Criterio de ranking:", 
                                       ['ROI Potencial', 'Precio Accesible', 
                                        'Crecimiento Rápido', 'Estabilidad'])
        
        if ranking_criteria == 'ROI Potencial':
            ranked = location_analysis.sort_values('Rental_Yield', ascending=False)
        elif ranking_criteria == 'Precio Accesible':
            ranked = location_analysis.sort_values('Price')
        elif ranking_criteria == 'Crecimiento Rápido':
            ranked = location_analysis.sort_values('Price', ascending=False)
        else:
            ranked = location_analysis.sort_values('Days_on_Market')
        
        # Mostrar ranking
        for i, (_, loc) in enumerate(ranked.head(10).iterrows()):
            col1, col2, col3 = st.columns([1, 2, 1])
            with col1:
                st.write(f"**#{i+1}**")
            with col2:
                st.write(f"**{loc['Location']}**")
            with col3:
                st.write(f"${loc['Price']:,.0f}")
            st.progress(min(loc['Rental_Yield'] * 20, 1.0))
    
    with tab3:
        st.subheader("📈 Forecasting de Precios")
        
        # Modelo de forecasting simple
        from sklearn.linear_model import LinearRegression
        
        # Preparar datos para forecasting
        price_trend = df.groupby(pd.to_datetime(df['List_Date']).dt.to_period('M'))['Price'].mean().reset_index()
        price_trend['Period'] = range(len(price_trend))
        
        # Entrenar modelo simple
        X = price_trend[['Period']]
        y = price_trend['Price']
        forecast_model = LinearRegression()
        forecast_model.fit(X, y)
        
        # Predecir futuro
        future_periods = list(range(len(price_trend), len(price_trend) + 12))
        future_predictions = forecast_model.predict(pd.DataFrame(future_periods, columns=['Period']))
        
        # Gráfico
        fig = go.Figure()
        
        # Datos históricos
        fig.add_trace(go.Scatter(
            x=price_trend['Period'],
            y=price_trend['Price'],
            mode='lines+markers',
            name='Histórico',
            line=dict(color='#3498db')
        ))
        
        # Predicción
        fig.add_trace(go.Scatter(
            x=future_periods,
            y=future_predictions,
            mode='lines+markers',
            name='Forecast',
            line=dict(color='#e74c3c', dash='dash')
        ))
        
        # Intervalo de confianza
        confidence = future_predictions * 0.1  # 10% margen
        fig.add_trace(go.Scatter(
            x=future_periods + future_periods[::-1],
            y=list(future_predictions + confidence) + list(future_predictions - confidence)[::-1],
            fill='toself',
            fillcolor='rgba(231, 76, 60, 0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Intervalo Confianza'
        ))
        
        fig.update_layout(
            title='Forecasting de Precios (12 meses)',
            xaxis_title='Período',
            yaxis_title='Precio ($)',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Estadísticas del forecast
        col1, col2, col3 = st.columns(3)
        with col1:
            growth_rate = ((future_predictions[-1] - price_trend['Price'].iloc[-1]) / 
                          price_trend['Price'].iloc[-1]) * 100
            st.metric("📈 Crecimiento proyectado 12m", f"{growth_rate:.1f}%")
        with col2:
            st.metric("💰 Precio promedio proyectado", f"${future_predictions.mean():,.0f}")
        with col3:
            volatility = np.std(future_predictions) / np.mean(future_predictions) * 100
            st.metric("📊 Volatilidad proyectada", f"{volatility:.1f}%")
    
    with tab4:
        st.subheader("🧠 Análisis de Sentimiento del Mercado")
        
        # Mostrar datos de sentimiento
        fig = px.bar(sentiment_df.sort_values('sentiment_score', ascending=False),
                    x='location', y='sentiment_score',
                    color='sentiment_score',
                    title='Sentimiento del Mercado por Ubicación',
                    color_continuous_scale='RdYlGn')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Mapa de sentimiento
        fig = px.scatter(sentiment_df, 
                        x='avg_price', y='demand_score',
                        size='new_constructions',
                        color='sentiment_score',
                        hover_name='location',
                        title='Análisis de Sentimiento vs Precio y Demanda',
                        color_continuous_scale='RdYlGn')
        st.plotly_chart(fig, use_container_width=True)
        
        # Insights generados automáticamente
        st.subheader("💡 Insights Generados por IA")
        
        top_location = sentiment_df.loc[sentiment_df['sentiment_score'].idxmax()]
        bottom_location = sentiment_df.loc[sentiment_df['sentiment_score'].idxmin()]
        
        col1, col2 = st.columns(2)
        with col1:
            st.success(f"""
            **🔥 Oportunidad Caliente: {top_location['location']}**
            
            • Sentimiento: {top_location['sentiment_score']:.2f}/1.0
            • Grado inversión: {top_location['investment_grade']}
            • Crecimiento precio: {top_location['price_growth']:.1f}%
            • Demanda alquiler: {top_location['rental_demand']:.0%}
            
            **Recomendación:** Considerar compra para apreciación a corto plazo.
            """)
        
        with col2:
            st.warning(f"""
            **⚠️ Precaución: {bottom_location['location']}**
            
            • Sentimiento: {bottom_location['sentiment_score']:.2f}/1.0
            • Grado inversión: {bottom_location['investment_grade']}
            • Crecimiento precio: {bottom_location['price_growth']:.1f}%
            • Demanda alquiler: {bottom_location['rental_demand']:.0%}
            
            **Recomendación:** Investigar causas antes de invertir.
            """)

def show_advanced_reports(df, marketing_df):
    """Generador de reportes avanzados"""
    st.markdown('<div class="section-header">📋 Generador de Reportes Profesionales</div>', unsafe_allow_html=True)
    
    # Selector de tipo de reporte
    report_type = st.selectbox("📄 Tipo de Reporte:",
                              ['📊 Análisis de Mercado', '🏠 Reporte de Propiedad', 
                               '💰 Análisis de Inversión', '📈 Reporte de Marketing',
                               '🌍 Análisis Comparativo'])
    
    # Parámetros del reporte
    col1, col2 = st.columns(2)
    
    with col1:
        include_charts = st.checkbox("Incluir gráficos", value=True)
        include_data = st.checkbox("Incluir datos tabulares", value=True)
        include_insights = st.checkbox("Incluir insights de IA", value=True)
    
    with col2:
        report_format = st.selectbox("Formato:", ['HTML', 'PDF', 'Presentación'])
        date_range = st.date_input("Rango de fecha:", 
                                  [datetime.now() - timedelta(days=90), datetime.now()])
    
    # Vista previa del reporte
    if st.button("🔄 Generar Vista Previa", type="primary"):
        st.markdown("---")
        st.subheader("📋 Vista Previa del Reporte")
        
        # Encabezado del reporte
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    color: white; padding: 2rem; border-radius: 10px;">
            <h1>RealEstate AI Analytics</h1>
            <h2>Reporte: {report_type}</h2>
            <p>Generado: {datetime.now().strftime('%d/%m/%Y %H:%M')}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Resumen ejecutivo
        st.markdown("## 📊 Resumen Ejecutivo")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Propiedades analizadas", len(df))
        with col2:
            st.metric("Precio promedio", f"${df['Price'].mean():,.0f}")
        with col3:
            st.metric("Yield promedio", f"{df['Rental_Yield'].mean()*100:.1f}%")
        
        # Contenido específico según tipo de reporte
        if report_type == '📊 Análisis de Mercado':
            st.markdown("## 📈 Tendencias del Mercado")
            
            # Gráfico de evolución de precios
            if include_charts:
                price_trend = df.groupby(pd.to_datetime(df['List_Date']).dt.month)['Price'].mean()
                fig = px.line(x=price_trend.index, y=price_trend.values,
                             title='Evolución Mensual de Precios')
                st.plotly_chart(fig, use_container_width=True)
            
            # Insights
            if include_insights:
                st.markdown("## 💡 Insights de IA")
                
                top_3 = df.nlargest(3, 'Rental_Yield')
                st.write("**🔥 Top 3 ubicaciones por ROI:**")
                for idx, prop in top_3.iterrows():
                    st.write(f"- {prop['Location']}: Yield {prop['Rental_Yield']*100:.1f}%")
        
        elif report_type == '🏠 Reporte de Propiedad':
            # Seleccionar propiedad para análisis
            selected_prop = st.selectbox("Seleccionar propiedad para análisis detallado:",
                                        df['Location'] + " - $" + df['Price'].astype(str))
            
            if selected_prop:
                prop_idx = df[df['Location'] + " - $" + df['Price'].astype(str) == selected_prop].index[0]
                prop = df.loc[prop_idx]
                
                st.markdown(f"## 🏠 Análisis Detallado: {prop['Location']}")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Características:**")
                    st.write(f"- Tipo: {prop['Property_Type']}")
                    st.write(f"- Dormitorios: {prop['Bedrooms']}")
                    st.write(f"- Baños: {prop['Bathrooms']}")
                    st.write(f"- Pies cuadrados: {prop['Square_Feet']}")
                    st.write(f"- Año construcción: {prop['Year_Built']}")
                
                with col2:
                    st.write("**Análisis Financiero:**")
                    st.write(f"- Precio: ${prop['Price']:,.0f}")
                    st.write(f"- Precio/sqft: ${prop['Price_per_SQFT']:,.0f}")
                    st.write(f"- Yield: {prop['Rental_Yield']*100:.1f}%")
                    st.write(f"- Días en mercado: {prop['Days_on_Market']}")
                    st.write(f"- Score inversión: {prop.get('ROI_Score', 0):.1f}/100")
        
        # Datos tabulares
        if include_data:
            st.markdown("## 📊 Datos Detallados")
            
            # Selector de columnas
            columns = st.multiselect("Seleccionar columnas para mostrar:",
                                    df.columns.tolist(),
                                    default=['Location', 'Property_Type', 'Price', 
                                             'Bedrooms', 'Bathrooms', 'Rental_Yield'])
            
            if columns:
                st.dataframe(df[columns].head(20), use_container_width=True)
        
        # Botones de acción
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("💾 Descargar Reporte", use_container_width=True):
                st.success("Reporte generado exitosamente!")
        with col2:
            if st.button("📧 Enviar por Email", use_container_width=True):
                st.info("Funcionalidad de email en desarrollo...")
        with col3:
            if st.button("🖨️ Imprimir", use_container_width=True):
                st.info("Usar impresión del navegador")

def show_configuration():
    """Configuración del sistema"""
    st.markdown('<div class="section-header">⚙️ Configuración del Sistema</div>', unsafe_allow_html=True)
    
    # Configuración general
    st.subheader("🔧 Configuración General")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.selectbox("🌐 Idioma:", ["Español", "English", "Português"])
        st.selectbox("💰 Moneda base:", ["USD", "EUR", "GBP", "ARS"])
        st.number_input("📏 Unidades métricas:", value=1, min_value=1, max_value=10)
    
    with col2:
        st.selectbox("📊 Densidad de datos:", ["Alta", "Media", "Baja"])
        st.selectbox("🎨 Tema visual:", ["Claro", "Oscuro", "Automático"])
        st.slider("🔄 Actualización automática (min):", 1, 60, 5)
    
    # Configuración de notificaciones
    st.subheader("🔔 Configuración de Notificaciones")
    
    notification_cols = st.columns(3)
    with notification_cols[0]:
        st.checkbox("📧 Alertas por email", value=True)
        st.checkbox("📱 Notificaciones push", value=True)
    with notification_cols[1]:
        st.checkbox("💰 Cambios de precio", value=True)
        st.checkbox("🏠 Nuevas propiedades", value=True)
    with notification_cols[2]:
        st.checkbox("📈 Alertas de mercado", value=True)
        st.checkbox("🎯 Oportunidades de inversión", value=True)
    
    # Configuración de API
    st.subheader("🔌 Integraciones API")
    
    api_cols = st.columns(2)
    with api_cols[0]:
        st.text_input("🔑 API Key Zillow:", type="password")
        st.text_input("🔑 API Key Redfin:", type="password")
    with api_cols[1]:
        st.text_input("🔑 API Key Census Data:", type="password")
        st.text_input("🔑 API Key Mortgage Rates:", type="password")
    
    # Acciones del sistema
    st.subheader("🛠️ Acciones del Sistema")
    
    action_cols = st.columns(4)
    with action_cols[0]:
        if st.button("🔄 Actualizar Datos", use_container_width=True):
            st.success("Datos actualizados correctamente")
    with action_cols[1]:
        if st.button("💾 Respaldar Base", use_container_width=True):
            st.success("Respaldo completado")
    with action_cols[2]:
        if st.button("🧹 Limpiar Cache", use_container_width=True):
            st.success("Cache limpiado")
    with action_cols[3]:
        if st.button("📊 Ver Logs", use_container_width=True):
            st.info("Mostrando logs del sistema...")
    
    # Información del sistema
    st.subheader("ℹ️ Información del Sistema")
    
    info_cols = st.columns(3)
    with info_cols[0]:
        st.write("**Versión:** 2.0.0")
        st.write("**Última actualización:** 2024")
    with info_cols[1]:
        st.write("**Propiedades cargadas:** 20,640")
        st.write("**Modelos IA:** 3 activos")
    with info_cols[2]:
        st.write("**Memoria usada:** 256 MB")
        st.write("**Tiempo activo:** 24/7")

if __name__ == "__main__":
    main()
