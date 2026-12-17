select
    cast(id as int64) as user_id,
    cast(age as int64) as age,
    coalesce(nullif(trim(cast(gender as string)), ''), 'Unknown') as gender,
    coalesce(nullif(trim(cast(country as string)), ''), 'Unknown') as country,
    coalesce(nullif(trim(cast(state as string)), ''), 'Unknown') as state,
    coalesce(nullif(trim(cast(city as string)), ''), 'Unknown') as city,
    coalesce(nullif(trim(cast(traffic_source as string)), ''), 'Unknown') as traffic_source,
    cast(created_at as timestamp) as created_at,
    cast(created_at as date) as created_date
from {{ source('thelook_ecommerce', 'users') }}
where id is not null
