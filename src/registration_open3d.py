import subprocess
import argparse

# Run the Open3D reconstruction system
# Pour tester sur d'autres images, il faut changer le fichier de configuration
# se trouvant dans lib/open3D/reconstruction_system/config/config.json
# et changer les chemins des images dans le fichier de configuration
# ou faire un autre fichier de configuration et le passer en argument


def main():
    parser = argparse.ArgumentParser(description="3D reconstruction using Open3D")
    parser.add_argument(
        "--config",
        type=str,
        default="../lib/open3D/reconstruction_system/config/config.json",
        help="Path to the configuration file",
    )

    args = parser.parse_args()
    args = [f"--{key} {value}" for key, value in vars(args).items()]
    args = args[0].split(" ")
    args.extend(["--make", "--register", "--refine", "--integrate"])
    subprocess.run(
        ["python3", "../lib/open3D/reconstruction_system/run_system.py"] + args
    )


if __name__ == "__main__":
    main()
