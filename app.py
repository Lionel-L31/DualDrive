import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title='Formulaire de véhicule', layout='centered')

DATA_PATH = Path(__file__).parent / 'voiture_clean_vscode.csv'

NUMERIC_FIELDS = [
    'age',
    'annual_income',
    'daily_commute_km',
    'weekly_travel_distance_km',
    'charging_station_accessibility',
    'nearest_charging_station_km',
    'technology_affinity_score',
    'range_anxiety_score',
    'battery_replacement_concern',
]

CATEGORICAL_FIELDS = [
    'city_type',
    'home_charging_available',
    'ev_adoption_likelihood',
]

LABEL_FIELD = 'recommandation'

@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Fichier introuvable : {path}')
    df = pd.read_csv(path, encoding='utf-8', on_bad_lines='skip')
    return df

@st.cache_data
def train_knn_model(df: pd.DataFrame):
    df = df.copy()
    df[LABEL_FIELD] = df[LABEL_FIELD].astype(int)

    X = df[NUMERIC_FIELDS + CATEGORICAL_FIELDS]
    y = df[LABEL_FIELD]

    X[CATEGORICAL_FIELDS] = X[CATEGORICAL_FIELDS].astype(str)

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FIELDS),
            ('cat', categorical_transformer, CATEGORICAL_FIELDS),
        ]
    )

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', KNeighborsClassifier(n_neighbors=5)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))
    return model, score

@st.cache_data
def load_model():
    df = load_data(DATA_PATH)
    model, score = train_knn_model(df)
    return model, score

st.title('Formulaire de données de véhicule')
st.write('Remplissez les informations ci-dessous pour obtenir une prédiction entre voiture électrique et voiture thermique.')

try:
    model, model_score = load_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error('Impossible de charger les données ou d’entraîner le modèle.')
    st.exception(exc)
    st.stop()

with st.form('vehicle_form'):
    age = st.number_input('Âge', min_value=16, max_value=100, value=35, step=1)
    annual_income = st.number_input('Revenu annuel (€)', min_value=0.0, value=25000.0, step=1000.0, format='%.2f')
    city_type = st.selectbox('Type de ville', ['Urban', 'Suburban', 'Rural'])
    daily_commute_km = st.number_input('Distance domicile-travail (km/jour)', min_value=0.0, value=20.0, step=0.1, format='%.1f')
    weekly_travel_distance_km = st.number_input('Distance parcourue par semaine (km)', min_value=0.0, value=100.0, step=0.1, format='%.1f')
    charging_station_accessibility = st.slider('Accessibilité aux bornes de recharge', 0.0, 10.0, 5.0, 0.1)
    nearest_charging_station_km = st.number_input('Distance à la borne la plus proche (km)', min_value=0.0, value=5.0, step=0.1, format='%.1f')
    home_charging_available = st.radio('Recharge à domicile disponible ?', ['Oui', 'Non'])
    technology_affinity_score = st.slider('Affinité avec la technologie', 0, 10, 6)
    range_anxiety_score = st.slider('Anxiété d’autonomie', 0, 10, 4)
    battery_replacement_concern = st.slider('Préoccupation remplacement batterie', 0, 10, 4)
    ev_adoption_likelihood = st.selectbox('Probabilité d’adoption d’un VE', ['Low', 'Medium', 'High'])

    submitted = st.form_submit_button('Envoyer')

if submitted:
    user_data = {
        'age': age,
        'annual_income': annual_income,
        'city_type': city_type,
        'daily_commute_km': daily_commute_km,
        'weekly_travel_distance_km': weekly_travel_distance_km,
        'charging_station_accessibility': charging_station_accessibility,
        'nearest_charging_station_km': nearest_charging_station_km,
        'home_charging_available': home_charging_available,
        'technology_affinity_score': technology_affinity_score,
        'range_anxiety_score': range_anxiety_score,
        'battery_replacement_concern': battery_replacement_concern,
        'ev_adoption_likelihood': ev_adoption_likelihood,
    }

    st.success('Formulaire soumis avec succès !')

    user_df = pd.DataFrame([user_data])
    prediction = model.predict(user_df)[0]
    probability = model.predict_proba(user_df)[0].max()
    label_map = {0: 'voiture thermique', 1: 'voiture électrique'}

    st.markdown('### Prédiction')
    st.write(f'Le modèle recommandé : **{label_map[prediction]}**')
else:
    st.info('Veuillez remplir le formulaire puis cliquer sur Envoyer.')
