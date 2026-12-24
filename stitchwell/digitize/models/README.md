# face_yunet.onnx

YuNet finds faces and the places of eyes, nose and mouth in photos. It is by Shiqi Yu and others, under the BSD 3-clause license in
`face_yunet.LICENSE.txt`, which can be combined with the GPL. The file is `onnx/yunet_n_320_320.onnx` from
https://github.com/ShiqiYu/libfacedetection.train, unchanged. OpenCV runs it (`cv2.FaceDetectorYN`), on this computer and without internet.

# subject_u2netp.onnx

U²-Net (the small version, u2netp) finds what a photo is about, so the background can be left out. It is by Xuebin Qin and others,
https://github.com/xuebinqin/U-2-Net, under the Apache License 2.0 in `subject_u2netp.LICENSE.txt`, which can be combined with the GPL.
The file is the ONNX version from the releases of https://github.com/danielgatis/rembg (`u2netp.onnx`, MIT license), unchanged.
OpenCV runs it, on this computer and without internet. On a Mac the system's own "lift subject from background" comes first.
