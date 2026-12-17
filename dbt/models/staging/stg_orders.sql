select
    cast(order_id as int64) as order_id,
    cast(user_id as int64) as user_id,
    coalesce(nullif(trim(cast(status as string)), ''), 'Unknown') as order_status,
    coalesce(nullif(trim(cast(gender as string)), ''), 'Unknown') as customer_gender,
    cast(num_of_item as int64) as num_of_items,
    cast(created_at as timestamp) as created_at,
    cast(created_at as date) as created_date,
    cast(shipped_at as timestamp) as shipped_at,
    cast(delivered_at as timestamp) as delivered_at,
    cast(returned_at as timestamp) as returned_at
from {{ source('thelook_ecommerce', 'orders') }}
where order_id is not null
