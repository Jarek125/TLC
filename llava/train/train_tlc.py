import argparse
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tlc_num_types", type=int, default=4)
    parser.add_argument("--tlc_alpha", type=float, default=2.0)
    parser.add_argument("--tlc_bias_temperature", type=float, default=1.0)
    parser.add_argument("--tlc_compat_init", type=str, default="diag_plus", choices=["diag_plus", "zeros"])
    parser.add_argument("--tlc_comp_beta", type=float, default=0.6)
    parser.add_argument("--tlc_comp_eps", type=float, default=1e-6)
    parser.add_argument("--tlc_res_gamma", type=float, default=0.4)
    parser.add_argument("--tlc_res_eps", type=float, default=1e-6)
    parser.add_argument("--tlc_obj_type_index", type=int, default=0)
    tlc_args, remaining = parser.parse_known_args()

    tlc_config = {
        "tlc_num_types": tlc_args.tlc_num_types,
        "tlc_alpha": tlc_args.tlc_alpha,
        "tlc_bias_temperature": tlc_args.tlc_bias_temperature,
        "tlc_compat_init": tlc_args.tlc_compat_init,
        "tlc_comp_beta": tlc_args.tlc_comp_beta,
        "tlc_comp_eps": tlc_args.tlc_comp_eps,
        "tlc_res_gamma": tlc_args.tlc_res_gamma,
        "tlc_res_eps": tlc_args.tlc_res_eps,
        "tlc_obj_type_index": tlc_args.tlc_obj_type_index,
    }

    sys.argv = [sys.argv[0]] + remaining
    from llava.train.train import train

    train(attn_implementation=None, tlc_config=tlc_config)


if __name__ == "__main__":
    main()

