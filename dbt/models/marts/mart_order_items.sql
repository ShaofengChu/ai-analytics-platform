{{
    config(
        materialized='incremental',
        unique_key='order_item_id',
        incremental_strategy='merge',
        partition_by={
            'field': 'created_date',
            'data_type': 'date',
            'granularity': 'day'
        },
        cluster_by=['product_category', 'order_status'],
        on_schema_change='fail'
    )
}}

with order_items as (
    select
        order_item_id,
        order_id,
        user_id,
        product_id,
        inventory_item_id,
        order_status,
        sale_price,
        created_at,
        created_date,
        shipped_at,
        delivered_at,
        returned_at,
        data_source
    from {{ ref('stg_order_items') }}
    {% if is_incremental() %}
    where created_date >= (
        select coalesce(date_sub(max(created_date), interval 3 day), date('1970-01-01'))
        from {{ this }}
    )
       or data_source = 'stream'
    {% endif %}
),

products as (
    select
        product_id,
        product_name,
        product_brand,
        product_category,
        product_department,
        product_sku,
        distribution_center_id,
        unit_cost
    from {{ ref('stg_products') }}
),

distribution_centers as (
    select
        distribution_center_id,
        distribution_center_name
    from {{ ref('stg_distribution_centers') }}
),

users as (
    select
        user_id,
        country as user_country,
        traffic_source as user_traffic_source,
        gender as user_gender
    from {{ ref('stg_users') }}
)

select
    oi.order_item_id,
    oi.order_id,
    oi.user_id,
    oi.product_id,
    oi.inventory_item_id,
    oi.order_status,
    oi.created_at,
    oi.created_date,
    oi.shipped_at,
    oi.delivered_at,
    oi.returned_at,
    oi.sale_price,
    coalesce(p.unit_cost, cast(0 as numeric)) as unit_cost,
    case
        when oi.order_status != 'Cancelled' then oi.sale_price
        else cast(0 as numeric)
    end as gross_revenue,
    case
        when oi.order_status = 'Returned' then oi.sale_price
        else cast(0 as numeric)
    end as return_amount,
    case
        when oi.order_status not in ('Cancelled', 'Returned') then oi.sale_price
        else cast(0 as numeric)
    end as net_revenue,
    case
        when oi.order_status not in ('Cancelled', 'Returned') then coalesce(p.unit_cost, cast(0 as numeric))
        else cast(0 as numeric)
    end as cogs,
    case
        when oi.order_status not in ('Cancelled', 'Returned')
            then oi.sale_price - coalesce(p.unit_cost, cast(0 as numeric))
        else cast(0 as numeric)
    end as gross_margin,
    (oi.order_status = 'Returned') as is_returned,
    (oi.order_status = 'Cancelled') as is_cancelled,
    oi.data_source,
    coalesce(p.product_name, 'Unknown') as product_name,
    coalesce(p.product_brand, 'Unknown') as product_brand,
    coalesce(p.product_category, 'Unknown') as product_category,
    coalesce(p.product_department, 'Unknown') as product_department,
    coalesce(p.product_sku, 'Unknown') as product_sku,
    coalesce(p.distribution_center_id, -1) as distribution_center_id,
    coalesce(dc.distribution_center_name, 'Unknown') as distribution_center_name,
    coalesce(u.user_country, 'Unknown') as user_country,
    coalesce(u.user_traffic_source, 'Unknown') as user_traffic_source,
    coalesce(u.user_gender, 'Unknown') as user_gender
from order_items as oi
left join products as p
    on oi.product_id = p.product_id
left join distribution_centers as dc
    on p.distribution_center_id = dc.distribution_center_id
left join users as u
    on oi.user_id = u.user_id
