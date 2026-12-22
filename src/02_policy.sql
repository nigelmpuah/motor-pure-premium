WITH s AS (
    SELECT IDpol,
           COUNT(*)         AS n,
           SUM(ClaimAmount) AS loss
    FROM sev
    WHERE ClaimAmount > 0
    GROUP BY IDpol
)
SELECT f.*,
       COALESCE(s.n, 0)    AS paid_n,
       COALESCE(s.loss, 0) AS loss
FROM freq f
LEFT JOIN s USING (IDpol)
