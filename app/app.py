import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Ventas Noviembre 2025",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stMetric {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .section-divider {
        margin: 2rem 0;
        border-bottom: 2px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)

# Función para cargar datos
@st.cache_data
def cargar_datos():
    """Carga el dataframe de inferencia transformado"""
    try:
        df = pd.read_csv('../data/processed/inferencia_df_transformado.csv')
        df['fecha'] = pd.to_datetime(df['fecha'])
        return df
    except Exception as e:
        st.error(f"❌ Error al cargar datos: {e}")
        st.stop()

# Función para cargar modelo
@st.cache_resource
def cargar_modelo():
    """Carga el modelo entrenado"""
    try:
        modelo = joblib.load('../models/modelo_final.joblib')
        return modelo
    except Exception as e:
        st.error(f"❌ Error al cargar modelo: {e}")
        st.stop()

# Función para aplicar ajustes de simulación
def aplicar_ajustes_simulacion(df_producto, ajuste_descuento, escenario_competencia):
    """
    Aplica los ajustes de descuento y competencia al dataframe del producto
    """
    df_sim = df_producto.copy()
    
    # Ajustar precio_venta según descuento
    # descuento negativo = menor descuento = mayor precio
    factor_descuento = 1 + (ajuste_descuento / 100)
    df_sim['precio_venta'] = df_sim['precio_base'] * factor_descuento
    
    # Ajustar precios de competencia según escenario
    factor_competencia = {
        "Actual (0%)": 1.0,
        "Competencia -5%": 0.95,
        "Competencia +5%": 1.05
    }[escenario_competencia]
    
    df_sim['precio_competencia'] = df_sim['precio_competencia'] * factor_competencia
    
    # Recalcular variables derivadas
    df_sim['descuento_porcentaje'] = ((df_sim['precio_venta'] - df_sim['precio_base']) / df_sim['precio_base']) * 100
    df_sim['ratio_precio'] = df_sim['precio_venta'] / df_sim['precio_competencia']
    
    return df_sim

def predecir_directo(df, modelo):
    df_pred = df.copy()

    # Features que espera el modelo
    feature_cols = list(modelo.feature_names_in_)

    # ===============================
    # Compatibilidad precios competencia
    # ===============================
    for col in ['Amazon', 'Decathlon', 'Deporvillage']:
        if col in feature_cols and col not in df_pred.columns:
            if 'precio_competencia' in df_pred.columns:
                df_pred[col] = df_pred['precio_competencia']
            else:
                # fallback ultra seguro
                df_pred[col] = 0.0

    # ===============================
    # Validación final
    # ===============================
    faltantes = set(feature_cols) - set(df_pred.columns)
    if faltantes:
        raise ValueError(f"❌ Faltan columnas para el modelo: {faltantes}")

    # ===============================
    # Predicción
    # ===============================
    X = df_pred[feature_cols]

    df_pred['unidades_vendidas_predichas'] = modelo.predict(X)
    df_pred['unidades_vendidas_predichas'] = df_pred['unidades_vendidas_predichas'].clip(lower=0)

    df_pred['ingresos_proyectados'] = (
        df_pred['unidades_vendidas_predichas'] * df_pred['precio_venta']
    )

    return df_pred




# Función para crear gráfico de predicción diaria
def crear_grafico_prediccion(df_pred):
    """Crea gráfico de línea con predicciones diarias"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Configurar estilo seaborn
    sns.set_style("whitegrid")
    
    # Crear línea de predicción
    sns.lineplot(
        data=df_pred,
        x='dia_mes',
        y='unidades_vendidas_predichas',
        marker='o',
        linewidth=2.5,
        markersize=6,
        color='#667eea',
        ax=ax
    )
    
    # Marcar Black Friday (día 28 de noviembre 2025)
    black_friday_row = df_pred[df_pred['dia_mes'] == 28]
    if not black_friday_row.empty:
        bf_dia = 28
        bf_ventas = black_friday_row['unidades_vendidas_predichas'].values[0]
        
        # Línea vertical
        ax.axvline(x=bf_dia, color='red', linestyle='--', linewidth=2, alpha=0.7)
        
        # Punto destacado
        ax.plot(bf_dia, bf_ventas, 'ro', markersize=12, zorder=5)
        
        # Anotación
        ax.annotate(
            '🛍️ Black Friday',
            xy=(bf_dia, bf_ventas),
            xytext=(bf_dia + 2, bf_ventas * 1.1),
            fontsize=12,
            fontweight='bold',
            color='red',
            arrowprops=dict(arrowstyle='->', color='red', lw=2)
        )
    
    # Configuración del gráfico
    ax.set_xlabel('Día de Noviembre', fontsize=12, fontweight='bold')
    ax.set_ylabel('Unidades Vendidas', fontsize=12, fontweight='bold')
    ax.set_title('Predicción Diaria de Ventas - Noviembre 2025', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    
    # Configurar eje X para mostrar todos los días
    ax.set_xticks(range(1, 31, 2))
    
    plt.tight_layout()
    return fig

# Función principal
def main():
    # Cargar datos y modelo
    df = cargar_datos()
    modelo = cargar_modelo()
    
    # SIDEBAR - Controles de Simulación
    st.sidebar.markdown("## 🎮 Controles de Simulación")
    st.sidebar.markdown("---")
    
    # Obtener lista de productos únicos
    #st.write("Columnas disponibles:", df.columns.tolist())
    #st.stop()
    productos = [
    col.replace("nombre_h_", "")
    for col in df.columns
    if col.startswith("nombre_h_")
    ]

    productos_sorted = sorted(productos)
    
    # Selector de producto
    producto_seleccionado = st.sidebar.selectbox(
        "📦 Seleccionar Producto",
        productos_sorted,
        help="Elige el producto para simular sus ventas"
    )
    
    st.sidebar.markdown("---")
    
    # Slider de descuento
    ajuste_descuento = st.sidebar.slider(
        "💰 Ajuste de Descuento",
        min_value=-50,
        max_value=50,
        value=0,
        step=5,
        format="%d%%",
        help="Ajusta el descuento: valores negativos = menos descuento (mayor precio), valores positivos = más descuento (menor precio)"
    )
    
    st.sidebar.markdown("---")
    
    # Selector de escenario de competencia
    escenario_competencia = st.sidebar.radio(
        "🏪 Escenario de Competencia",
        ["Actual (0%)", "Competencia -5%", "Competencia +5%"],
        help="Simula cambios en los precios de la competencia"
    )
    
    st.sidebar.markdown("---")
    
    # Botón de simulación
    simular = st.sidebar.button(
        "🚀 Simular Ventas",
        type="primary",
        use_container_width=True
    )
    
    # Información adicional
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ Información")
    st.sidebar.info(
        "Esta simulación utiliza predicciones recursivas día por día, "
        "actualizando los lags con las predicciones anteriores para mantener "
        "la dependencia temporal del modelo."
    )
    
    # ZONA PRINCIPAL
    st.markdown('<h1 class="main-header">📊 Dashboard de Predicción de Ventas</h1>', unsafe_allow_html=True)
    st.markdown(f"### Simulación para **{producto_seleccionado}** - Noviembre 2025")
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    
    # Si se presiona el botón de simular
    if simular:
        with st.spinner('🔄 Realizando predicciones recursivas...'):
            # Filtrar datos del producto seleccionado
            col_producto = f"nombre_h_{producto_seleccionado}"
            df_producto = df[df[col_producto] == 1].copy()
            
            if df_producto.empty:
                st.error(f"❌ No se encontraron datos para el producto: {producto_seleccionado}")
                return
            
            # Aplicar ajustes de simulación
            df_sim = aplicar_ajustes_simulacion(df_producto, ajuste_descuento, escenario_competencia)
            
            # Realizar predicciones recursivas
            df_pred = predecir_directo(df_sim, modelo)
            
            # Guardar en session_state para mantener los resultados
            st.session_state['df_pred'] = df_pred
            st.session_state['producto_actual'] = producto_seleccionado
            st.session_state['ajuste_descuento'] = ajuste_descuento
            st.session_state['escenario_competencia'] = escenario_competencia
    
    # Mostrar resultados si existen
    if 'df_pred' in st.session_state and st.session_state['producto_actual'] == producto_seleccionado:
        df_pred = st.session_state['df_pred']
        
        # KPIs DESTACADOS
        st.markdown("## 📈 Métricas Clave")
        col1, col2, col3, col4 = st.columns(4)
        
        total_unidades = df_pred['unidades_vendidas_predichas'].sum()
        total_ingresos = df_pred['ingresos_proyectados'].sum()
        precio_promedio = df_pred['precio_venta'].mean()
        descuento_promedio = df_pred['descuento_porcentaje'].mean()
        
        with col1:
            st.metric(
                label="📦 Unidades Totales",
                value=f"{int(total_unidades):,}",
                delta=f"{int(total_unidades/30)} unidades/día"
            )
        
        with col2:
            st.metric(
                label="💰 Ingresos Proyectados",
                value=f"€{total_ingresos:,.2f}",
                delta=f"€{total_ingresos/30:.2f}/día"
            )
        
        with col3:
            st.metric(
                label="💳 Precio Promedio",
                value=f"€{precio_promedio:.2f}",
                delta=f"{st.session_state['ajuste_descuento']:+d}% descuento"
            )
        
        with col4:
            st.metric(
                label="🏷️ Descuento Promedio",
                value=f"{descuento_promedio:.1f}%"
            )
        
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        
        # GRÁFICO DE PREDICCIÓN DIARIA
        st.markdown("## 📊 Predicción Diaria")
        fig = crear_grafico_prediccion(df_pred)
        st.pyplot(fig)
        plt.close()
        
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        
        # TABLA DETALLADA
        st.markdown("## 📋 Detalle Diario")
        
        # Preparar tabla para mostrar
        df_tabla = df_pred[['fecha', 'dia_semana', 'precio_venta', 'precio_competencia', 
                            'descuento_porcentaje', 'unidades_vendidas_predichas', 
                            'ingresos_proyectados']].copy()
        
        df_tabla['fecha'] = df_tabla['fecha'].dt.strftime('%Y-%m-%d')
        df_tabla['dia_semana'] = df_tabla['dia_semana'].map({
            0: 'Lunes', 1: 'Martes', 2: 'Miércoles', 3: 'Jueves', 
            4: 'Viernes', 5: 'Sábado', 6: 'Domingo'
        })
        
        # Renombrar columnas
        df_tabla.columns = ['Fecha', 'Día', 'Precio Venta (€)', 'Precio Competencia (€)', 
                           'Descuento (%)', 'Unidades', 'Ingresos (€)']
        
        # Formatear números
        df_tabla['Precio Venta (€)'] = df_tabla['Precio Venta (€)'].apply(lambda x: f"{x:.2f}")
        df_tabla['Precio Competencia (€)'] = df_tabla['Precio Competencia (€)'].apply(lambda x: f"{x:.2f}")
        df_tabla['Descuento (%)'] = df_tabla['Descuento (%)'].apply(lambda x: f"{x:.1f}")
        df_tabla['Unidades'] = df_tabla['Unidades'].apply(lambda x: f"{int(x)}")
        df_tabla['Ingresos (€)'] = df_tabla['Ingresos (€)'].apply(lambda x: f"{x:.2f}")
        
        # Agregar emoji a Black Friday
        fecha_bf = pd.to_datetime('2025-11-28')
        df_tabla.loc[df_pred['fecha'] == fecha_bf, 'Fecha'] = '🛍️ ' + df_tabla.loc[df_pred['fecha'] == fecha_bf, 'Fecha']
        
        st.dataframe(df_tabla, use_container_width=True, height=400)
        
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        
        # COMPARATIVA DE ESCENARIOS
        st.markdown("## 🔄 Comparativa de Escenarios de Competencia")
        st.markdown("*Comparación de resultados manteniendo el descuento actual pero variando precios de competencia*")
        
        # Calcular los 3 escenarios
        escenarios = ["Actual (0%)", "Competencia -5%", "Competencia +5%"]
        resultados_escenarios = {}
        
        with st.spinner('Calculando escenarios...'):
            for escenario in escenarios:
                col_producto = f"nombre_h_{producto_seleccionado}"

                df_esc = aplicar_ajustes_simulacion(
                    df[df[col_producto] == 1].copy(),
                    st.session_state['ajuste_descuento'],
                    escenario
                )

                df_pred_esc = predecir_directo(df_esc, modelo)

                resultados_escenarios[escenario] = {
                    'unidades': df_pred_esc['unidades_vendidas_predichas'].sum(),
                    'ingresos': df_pred_esc['ingresos_proyectados'].sum()
                }
        
        col1, col2, col3 = st.columns(3)
        
        for idx, (escenario, col) in enumerate(zip(escenarios, [col1, col2, col3])):
            with col:
                st.markdown(f"### {escenario}")
                st.metric(
                    "📦 Unidades",
                    f"{int(resultados_escenarios[escenario]['unidades']):,}"
                )
                st.metric(
                    "💰 Ingresos",
                    f"€{resultados_escenarios[escenario]['ingresos']:,.2f}"
                )
        
        # Gráfico comparativo
        fig_comp, ax = plt.subplots(figsize=(10, 5))
        
        escenarios_nombres = list(resultados_escenarios.keys())
        unidades_valores = [resultados_escenarios[e]['unidades'] for e in escenarios_nombres]
        
        sns.barplot(x=escenarios_nombres, y=unidades_valores, palette=['#667eea', '#764ba2', '#667eea'], ax=ax)
        ax.set_ylabel('Unidades Totales', fontsize=12, fontweight='bold')
        ax.set_xlabel('Escenario', fontsize=12, fontweight='bold')
        ax.set_title('Comparación de Unidades por Escenario', fontsize=14, fontweight='bold', pad=20)
        
        # Agregar valores en las barras
        for i, v in enumerate(unidades_valores):
            ax.text(i, v, f'{int(v):,}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig_comp)
        plt.close()
        
    else:
        # Mensaje inicial
        st.info("👈 Usa los controles del sidebar para configurar la simulación y presiona **'Simular Ventas'** para ver los resultados.")
        
        # Mostrar información sobre el dataset
        st.markdown("### 📊 Información del Dataset")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            productos = [c for c in df.columns if c.startswith("nombre_h_")]
            st.metric("Productos Disponibles", len(productos))
        
        with col2:
            st.metric("Días de Noviembre", len(df['fecha'].unique()))
        
        with col3:
            st.metric("Total de Registros", len(df))

if __name__ == "__main__":
    main()