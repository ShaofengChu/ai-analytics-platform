{{
    config(
        materialized='table',
        cluster_by=['product_category', 'product_department']
    )
}}

select
    p.product_id,
    p.product_name,
    p.product_brand,
    p.product_category,
    p.product_department,
    p.product_sku,
    p.distribution_center_id,
    coalesce(dc.distribution_center_name, 'Unknown') as distribution_center_name,
    p.unit_cost,
    p.retail_price,
    cast(p.retail_price - p.unit_cost as numeric) as unit_margin
from {{ ref('stg_products') }} as p
left join {{ ref('stg_distribution_centers') }} as dc
    on p.distribution_center_id = dc.distribution_center_id
