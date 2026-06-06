import os
import argparse
import torch
from pytorch_lightning import Trainer, loggers
from pytorch_lightning.callbacks import ModelCheckpoint
from image2reverb.diffusion_model import Image2Reverb
from image2reverb.dataset import Image2ReverbDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_gpus", type=int, default=2, help="How many GPUs to train with.")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument("--checkpoints_dir", type=str, default="./checkpoints_image2reverb", help="Model location.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size.")
    parser.add_argument("--encoder_path", type=str, default="resnet50_places365.pth.tar", help="Path to pre-trained Encoder ResNet50 model.")
    parser.add_argument("--depthmodel_path", type=str, default="checkpoints/depth_anything_v2_metric_hypersim_vitl.pth", help="Path to Depth Anything V2 metric indoor checkpoint, or a monodepth2 directory for legacy runs.")
    parser.add_argument("--depth_backend", type=str, default="auto", choices=["auto", "depth_anything_v2_metric", "monodepth2"], help="Depth model backend.")
    parser.add_argument("--depth_anything_encoder", type=str, default="auto", choices=["auto", "vits", "vitb", "vitl", "vitg"], help="Depth Anything V2 encoder size. Auto infers it from the checkpoint name.")
    parser.add_argument("--depth_anything_input_size", type=int, default=518, help="Depth Anything V2 inference size before resizing depth back to the image.")
    parser.add_argument("--depth_anything_max_depth", type=float, default=20.0, help="Indoor metric max depth in meters for Depth Anything V2 Hypersim checkpoints.")
    parser.add_argument("--dataset", type=str, default="./datasets/image2reverb", help="Dataset path.")
    parser.add_argument("--room_csv_path", type=str, default=None, help="Optional path to room_ids.csv.")
    parser.add_argument("--niter", type=int, default=200, help="Number of training iters.")
    parser.add_argument("--from_pretrained", type=str, default=None, help="Path to a compatible pretrained model.")
    parser.add_argument("--spectrogram", type=str, default="stft", help="Spectrogram type.")
    parser.add_argument("--d_threshold", type=float, default=None, help="Legacy GAN argument. Kept for checkpoint/config compatibility.")
    parser.add_argument("--version", type=str, default=None, help="Experiment version.")
    parser.add_argument("--no_depth", action="store_true", help="Don't apply the pre-trained depth model.")
    parser.add_argument("--no_places", action="store_true", help="Don't load Places365 weights for Encoder.")
    parser.add_argument("--no_t60p", action="store_true", help="Don't apply the T60-style objective term.")
    parser.add_argument("--diffusion_steps", type=int, default=1000, help="Number of forward diffusion training steps.")
    parser.add_argument("--sampling_steps", type=int, default=24, help="Number of reverse diffusion steps used for validation/testing.")
    parser.add_argument("--guidance_scale", type=float, default=3.0, help="Classifier-free guidance scale during sampling.")
    parser.add_argument("--condition_dropout", type=float, default=0.1, help="Condition dropout ratio for classifier-free guidance training.")
    parser.add_argument("--diffusion_channels", type=int, default=32, help="Base channel count of the diffusion decoder.")
    parser.add_argument("--lambda_room", type=float, default=1.0, help="Extra weight for same-room negatives in cross-modal InfoNCE.")
    parser.add_argument("--lambda_pos", type=float, default=1.0, help="Extra weight for same-room nearby-position negatives in cross-modal InfoNCE.")
    parser.add_argument("--sigma_pos", type=float, default=1.0, help="Spatial scale used by the position-aware negative weighting term.")
    args = parser.parse_args()

    if args.no_places:
        args.encoder_path = None
        
    if args.no_depth:
        args.depthmodel_path = None

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    # Model dir
    folder = args.checkpoints_dir
    if not os.path.isdir(folder):
        os.makedirs(folder)

    cuda = torch.cuda.is_available()
    train_set = Image2ReverbDataset(
        args.dataset,
        "train",
        args.spectrogram,
        optional_inputs=True,
        return_availability=True,
        missing_points="zero",
        room_csv_path=args.room_csv_path,
    )
    val_set = Image2ReverbDataset(
        args.dataset,
        "val",
        args.spectrogram,
        optional_inputs=True,
        return_availability=True,
        missing_points="zero",
        room_csv_path=args.room_csv_path,
    )

    train_dataset = torch.utils.data.DataLoader(train_set, shuffle=True, num_workers=args.num_workers, pin_memory=cuda, persistent_workers=args.num_workers > 0, batch_size=args.batch_size)
    # pin_memory 从cuda改成False
    val_dataset = torch.utils.data.DataLoader(val_set, num_workers=args.num_workers, pin_memory=cuda, persistent_workers=args.num_workers > 0, batch_size=args.batch_size)
    #0807 cxw改 原来的num_work=8
    # Main model
    model = Image2Reverb(
        args.encoder_path,
        args.depthmodel_path,
        spec=args.spectrogram,
        d_threshold=args.d_threshold,
        t60p=not args.no_t60p,
        diffusion_steps=args.diffusion_steps,
        sampling_steps=args.sampling_steps,
        guidance_scale=args.guidance_scale,
        condition_dropout=args.condition_dropout,
        diffusion_channels=args.diffusion_channels,
        lambda_room=args.lambda_room,
        lambda_pos=args.lambda_pos,
        sigma_pos=args.sigma_pos,
        depth_backend=args.depth_backend,
        depth_anything_encoder=args.depth_anything_encoder,
        depth_anything_input_size=args.depth_anything_input_size,
        depth_anything_max_depth=args.depth_anything_max_depth,
    )
    
    # Model training
    logger = loggers.TensorBoardLogger(
        args.checkpoints_dir,
        version=args.version
    )

    checkpoint_callback = ModelCheckpoint(

        # dirpath=os.path.join(args.checkpoints_dir, args.version),
        filename="image2reverb_{epoch:04d}.ckpt",
        # period=10,
        save_top_k=-1,
        verbose=True,
    )
    
    trainer = Trainer(
        accelerator="gpu" if cuda else "cpu",
        devices=args.n_gpus if cuda else 1,
        auto_scale_batch_size="binsearch",
        benchmark=True,
        max_epochs=args.niter,
        resume_from_checkpoint=args.from_pretrained,
        default_root_dir=args.checkpoints_dir,
        callbacks=[checkpoint_callback],
        logger=logger
    )
    
    trainer.fit(model, train_dataset, val_dataset)


if __name__ == "__main__":
    main()
