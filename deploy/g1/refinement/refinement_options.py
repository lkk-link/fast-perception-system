"""Command-line options for the G1 local refinement worker."""
from argparse import BooleanOptionalAction


def add_options(parser):
    from mc_amr import LOW, POLICIES
    parser.add_argument('--resolution-policy', choices=POLICIES, default='map_certified')
    parser.add_argument('--low-res', choices=LOW, default='384x512')
    parser.add_argument('--fixed-interval', type=int,
                        help='Override the fixed_interval HD period in accepted frames '
                             '(default: same initial token and 7/25 HD rate as map_certified)')
    parser.add_argument('--radius-m', type=float, default=1.)
    parser.add_argument('--halo-m', type=float, default=.4)
    parser.add_argument('--keep-radius-m', type=float, default=3.5)
    parser.add_argument('--interval-seconds', type=float, default=2.)
    parser.add_argument('--instance-interval-seconds', type=float, default=2.)
    parser.add_argument('--max-patch-age', type=float, default=4.)
    parser.add_argument('--warm-frames', type=int, default=40)
    parser.add_argument('--point-cap', type=int, default=35_000)
    parser.add_argument('--cluster-mesh-at-cap', action='store_true')
    parser.add_argument('--timeout', type=float, default=12.)
    parser.add_argument('--no-background-refinement', dest='background_refinement', action='store_false',
                        help='Skip PTv3 and SuperCluster workers and jobs while retaining foreground processing')
    parser.add_argument('--resident', action='store_true')
    parser.add_argument('--sc-feature-chunk', type=int, choices=(4096, 8192, 16384))
    parser.add_argument('--cache-sc-config', action='store_true')
    parser.add_argument('--skip-unneeded-sc', action='store_true')
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument('--tf32-irsa', action='store_true')
    precision.add_argument('--bf16-irsa-encoder', action='store_true')
    parser.add_argument('--fp16-irsa', action=BooleanOptionalAction, default=True)
    parser.add_argument('--prune-irsa-aux', action=BooleanOptionalAction, default=True)
    parser.add_argument('--vectorize-irsa-panoptic', action=BooleanOptionalAction, default=True)
    parser.add_argument('--recycle-native-features', action='store_true')
    parser.add_argument('--semantics-only', action='store_true')
    parser.add_argument('--refine-occupancy', action='store_true')
    parser.add_argument('--mesh-occupancy-completion', action='store_true',
                        help='Fill unknown occupancy from the latest eligible local mesh')
    parser.add_argument('--surface-margin-m', type=float, default=0.)
    parser.add_argument('--occupancy-retention-margin-m', type=float,
                        help='Retain coarse occupied cells within this fine TSDF margin in meters')
    parser.add_argument('--semantic-surface-margin-m', type=float, default=0.)
    parser.add_argument('--fill-unknown-semantics', action='store_true')
    parser.add_argument('--require-neighbor-semantic-support', action='store_true',
                        help='Require a face-adjacent native voxel of the same class to fill unknown semantics')
    parser.add_argument('--overwrite-ids', action='store_true')
    parser.add_argument('--archive-jobs', action='store_true')
    parser.add_argument('--stage-timing', action='store_true')
    parser.add_argument('--background-snapshot-io', action='store_true')
    parser.add_argument('--background-proposal-io', action='store_true',
                        help='Read completed proposals and remove successful job directories in the refinement worker')
    parser.add_argument('--device-irsa-output', action='store_true')
    parser.add_argument('--reuse-native-inputs', action='store_true')
    parser.add_argument('--ordered-feature-mask', action='store_true')
    parser.add_argument('--reuse-feature-image', action='store_true')
    parser.add_argument('--selective-local-tracks', action='store_true')
    parser.add_argument('--batch-instance-evidence', action='store_true')
    parser.add_argument('--freeze-startup-gc', action='store_true')
    parser.add_argument('--compact-track-catalog', action='store_true')
    parser.add_argument('--ptv3-cpu-threads', type=int,
                        help='Use that many CPU threads for the resident semantic worker')
    parser.add_argument('--correct-weak-semantics', action='store_true')
    parser.add_argument('--extend-stable-matches', action='store_true',
                        help='Fill blank native IDs with guarded same-class stable matches')
