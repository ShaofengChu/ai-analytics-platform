select
    cast(id as int64) as order_item_id,
    cast(order_id as int64) as order_id,
    cast(user_id as int64) as user_id,
    cast(product_id as int64) as product_id,
    cast(inventory_item_id as int64) as inventory_item_id,
    coalesce(nullif(trim(cast(status as string)), ''), 'Unknown') as order_status,
    cast(round(cast(sale_price as numeric), 2) as numeric) as sale_price,
    cast(created_at as timestamp) as created_at,
    cast(created_at as date) as created_date,
    cast(shipped_at as timestamp) as shipped_at,
    cast(delivered_at as timestamp) as delivered_at,
    cast(returned_at as timestamp) as returned_at
from {{ source('thelook_ecommerce', 'order_items') }}
where id is not null
