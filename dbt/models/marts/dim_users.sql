{{
    config(
        materialized='table',
        cluster_by=['country', 'traffic_source']
    )
}}

select
    user_id,
    age,
    gender,
    country,
    state,
    city,
    traffic_source,
    created_at,
    created_date
from {{ ref('stg_users') }}
