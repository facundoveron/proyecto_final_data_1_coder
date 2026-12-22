
# PPDAC

# Definición del Problema y Carga

- Contexto: ¿Qué problema estás intentando resolver?
- Objetivo: ¿Cuál es la pregunta analítica principal?
- Ingesta: Carga del dataset y descripción de las fuentes.


# ¿Qué problema estás intentando resolver?

Cual es el precio real de una habitacion de airbnb? 


# ¿Cuál es la pregunta analítica principal?

Cuales son las caracterisiticas que determinan el precio de una habitacion de airbnb? 

# Datos

El dataset sale de la plataforma de kangle, el Link: __https://www.kaggle.com/datasets/datavidia/airbnb-property-rental-price__

## Descripción

Este dataset contiene informacion sobre el alojamiento de airbnb. Muestra informacion general sobre el alojamiento, detalles de afritiones, ubicacion, precios, disponibilidad, puntuaciones, etc.

## Volumen

- Filas(observaciones): 261.894
- Variables(variables): 55 

    1. 54 features
    2. 1 label 

## Detalle de las columnas

### Identificación y detalles del anuncio:

- `id`: Identificador único para cada anuncio.
- `name,` `description`: Descripciones textuales del listado.
- `property_type`: Tipo de propiedad (por ejemplo, apartamento, casa, habitación privada).
- `room_type`: El tipo de habitación que se ofrece (por ejemplo, casa/apartamento completo, habitación privada).
- `accommodates`: Número de huéspedes que puede alojar el alojamiento.
- `bathrooms, bathrooms_text, bedrooms, beds`: Detalles sobre los atributos físicos de la propiedad.
- `amenities`: Lista de servicios ofrecidos por el anuncio.

### Información del host:

- `host_id`, `host_name`: Identificadores y nombres únicos para los hosts.
- `host_since`: Fecha en que el anfitrión se unió a Airbnb.
- `host_location`, `host_about`: Información sobre la ubicación y la autodescripción del anfitrión.
- `host_response_time`, `host_response_rate`, `host_acceptance_rate`: Métricas sobre la capacidad de respuesta del anfitrión y la aceptación de reservas.
- `host_is_superhost`: Indica si el host es un "Superhost".
- `host_neighbourhood`: El barrio donde reside el anfitrión (si se proporciona).
- `host_listings_count`, `host_total_listings_count`: Número de anuncios del anfitrión.
- `host_verifications`, `host_has_profile_pic`, `host_identity_verified`: Estado de verificación del host.

### Datos de ubicación:

- `latitude`, `longitude`: Coordenadas geográficas del listado.
- `neighbourhood`, `neighbourhood_overview`, `neighbourhood_cleansed`: Información sobre el vecindario del anuncio, siendo neighbourhood_cleansedprobablemente una versión estandarizada.
- `city`: La ciudad donde se encuentra el anuncio.


### Precios y disponibilidad:

- `price`: El precio por noche del anuncio.
- `has_availability`: Indica si el anuncio tiene disponibilidad.
- `availability_30`, `availability_60`, `availability_90`, `availability_365`: Número de días disponibles en varios períodos futuros.
- `availability_eoy`: Disponibilidad a finales de año.

### Revisar puntuaciones y actividad:

- `number_of_reviews`, `number_of_reviews_ltm`, `number_of_reviews_l30d`: Reseñas totales y reseñas en los últimos 12 meses (ltm) y 30 días (l30d).
- `number_of_reviews_ly`: Número de reseñas en el último año.
- `first_review`, `last_review`: Fechas de la primera y la última revisión.
- `review_scores_rating`, `review_scores_accuracy`, `review_scores_cleanliness`, `review_scores_checkin`, `review_scores_communication`, `review_scores_location`, `review_scores_value`: Desglose detallado de las puntuaciones de las revisiones.
- `reviews_per_month`: Número promedio de reseñas por mes.
- `estimated_occupancy_l365d`, `estimated_revenue_l365d`: Estimación de ocupación e ingresos durante los últimos 365 días.

----

# Limpieza y Análisis Exploratorio (EDA)

## Saneamiento: 

### Tratamiento de nulos

### Duplicados 

### Errores de tipo

## Visualización: 

Al menos 3 gráficos significativos que revelen patrones o correlaciones. No pongas gráficos por poner; explica qué significa cada uno.


## Analizando los precios (variable objetivo)
La media del precio es 207.03, la mediana es 136.00.
La diferencia entre ambas es 71.03.
Por lo tanto, presenta asimetría positiva (sesgo a la derecha).

