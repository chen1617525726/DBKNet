import os
from argparse import ArgumentParser
from PIL import Image
from tqdm import tqdm
import numpy as np

from mmseg.apis import inference_segmentor, init_segmentor


def main():
    parser = ArgumentParser()
    parser.add_argument('--config', required=True, help='config name, e.g. unet')
    parser.add_argument('--work_dirs', default='./work_dirs', help='work_dirs path')
    parser.add_argument('--checkpoint', default='iter_10000.pth', help='checkpoint file name')
    parser.add_argument('--device', default='cuda:0', help='cuda:0 or cpu')
    parser.add_argument('--test_path', default='./datasets/test/images', help='test image folder')
    parser.add_argument('--save_root', default='./datasets/pred', help='prediction save root')
    args = parser.parse_args()

    config_file = os.path.join(args.work_dirs, args.config, f'{args.config}.py')
    checkpoint_file = os.path.join(args.work_dirs, args.config, args.checkpoint)
    save_path = os.path.join(args.save_root, args.config)
    os.makedirs(save_path, exist_ok=True)

    model = init_segmentor(config_file, checkpoint_file, device=args.device)

    file_list = [f for f in os.listdir(args.test_path)
                 if f.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg'))]

    for file in tqdm(file_list, desc=f'Infer {args.config}'):
        img_path = os.path.join(args.test_path, file)
        result = inference_segmentor(model, img_path)

        if isinstance(result, (list, tuple)):
            pred = result[0]
        else:
            pred = result

        pred = pred.astype(np.uint8)
        save_file = os.path.join(save_path, os.path.splitext(file)[0] + '.png')
        Image.fromarray(pred).save(save_file)

    print(f'预测完成，结果保存在: {save_path}')


if __name__ == '__main__':
    main()