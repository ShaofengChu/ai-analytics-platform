select
    cast(id as int64) as distribution_center_id,
    coalesce(nullif(trim(cast(name as string)), ''), 'Unknown') as distribution_center_name,
    cast(latitude as float64) as latitude,
    cast(longitude as float64) as longitude
from {{ source('thelook_ecommerce', 'distribution_centers') }}
where id is not null
