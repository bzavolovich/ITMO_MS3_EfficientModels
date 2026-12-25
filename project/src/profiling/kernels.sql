-- Associate CUDA work with the CPU scopes that launched it, not scopes with
-- overlapping timestamps. Ignore GPU annotations: they duplicate kernel time.
WITH labels AS (
  SELECT f.slice_in AS id,
    max(CASE WHEN a.name IN ('owl.first_forward', 'owl.decode')
             THEN substr(a.name, 5) END) AS phase,
    max(CASE WHEN a.name IN ('owl.mlp', 'owl.attention', 'owl.lm_head', 'owl.vision')
             THEN substr(a.name, 5) END) AS component
  FROM flow f JOIN ancestor_slice(f.slice_out) a
  WHERE a.category = 'user_annotation'
  GROUP BY f.slice_in
)
SELECT s.ts, s.dur, s.category,
       hash(s.name,
            coalesce(extract_arg(s.arg_set_id, 'args.grid[0]'), 0),
            coalesce(extract_arg(s.arg_set_id, 'args.grid[1]'), 0),
            coalesce(extract_arg(s.arg_set_id, 'args.grid[2]'), 0),
            coalesce(extract_arg(s.arg_set_id, 'args.block[0]'), 0),
            coalesce(extract_arg(s.arg_set_id, 'args.block[1]'), 0),
            coalesce(extract_arg(s.arg_set_id, 'args.block[2]'), 0)) AS signature,
       coalesce(l.phase, 'outside_forward') AS phase,
       coalesce(l.component, 'other') AS component
FROM slice s LEFT JOIN labels l USING (id)
WHERE s.category IN ('kernel', 'gpu_memcpy', 'gpu_memset')
ORDER BY s.ts, s.id;
