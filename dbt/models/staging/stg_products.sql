select
    cast(id as int64) as product_id,
    coalesce(nullif(trim(cast(name as string)), ''), 'Unknown') as product_name,
    coalesce(nullif(trim(cast(brand as string)), ''), 'Unknown') as product_brand,
    coalesce(nullif(trim(cast(category as string)), ''), 'Unknown') as product_category,
    coalesce(nullif(trim(cast(department as string)), ''), 'Unknown') as product_department,
    coalesce(nullif(trim(cast(sku as string)), ''), 'Unknown') as product_sku,
    cast(distribution_center_id as int64) as distribution_center_id,
    cast(round(cast(cost as numeric), 2) as numeric) as unit_cost,
    cast(round(cast(retail_price as numeric), 2) as numeric) as retail_price
from {{ source('thelook_ecommerce', 'products') }}
where id is not null
