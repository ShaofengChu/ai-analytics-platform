{{
    config(
        materialized='table'
    )
}}

{% if target.type == 'bigquery' %}
with days as (
    select day
    from unnest(
        generate_date_array(date('2019-01-01'), date('2030-12-31'), interval 1 day)
    ) as day
)
select
    day as date_day
from days
{% else %}
with days as (
    select
        cast(d as date) as date_day
    from range(date '2019-01-01', date '2031-01-01', interval 1 day) as t(d)
)
select
    date_day
from days
{% endif %}
