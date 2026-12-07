# C3Net
PyTorch codes for "[C3Net: Confidence-Aware Joint Cloud Detection and Cloud Removal Framework for Satellite Videos]".

Authors: Xianyu Jin, [Jiang He*](https://jianghe96.github.io/), [Qiangqiang Yuan](https://www.sgg.whu.edu.cn/info/1425/2104.htm), [Xin Su](https://jszy.whu.edu.cn/xinsu_rs/zh_CN/index.htm), [Huanfeng Shen](https://sres.whu.edu.cn/info/3171/300331.htm), and [Liangpei Zhang](https://www.zhangliangpei.cn/)<br>
Wuhan University and Technical University of Munich

### Abstract
Cloud occlusions severely degrade the visual quality of satellite videos and significantly limit the performance of subsequent Earth observation applications. Although related studies have been explored recently for cloud detection and removal in satellite videos, existing methods generally treat cloud-contaminated regions uniformly, overlooking the heterogeneous information availability caused by different cloud opacities and temporal visibility, which results in compromised restoration quality in severely occluded regions. In this paper, we propose C3Net, a confidence-aware joint cloud detection and cloud removal framework for satellite videos, which explicitly models hierarchical information availability to guide cloud restoration from both semantic and confidence perspectives. Specifically, a prototype-driven visibility stratification (PVS) module is developed to decompose binary cloud masks into thick-cloud and thin-cloud regions in a zero-shot manner via adaptive visibility estimation, providing fine-grained cloud state priors without additional supervision. Furthermore, an availability-guided restoration (AGR) module is proposed to jointly model temporal availability, detection reliability, and spatial recoverability, which are integrated through a hybrid reliability calibration mechanism to dynamically regulate spatiotemporal feature propagation. Furthermore, a task-specific uncertainty quantification strategy is developed to model the uncertainty of detection and removal outputs, providing reliable confidence estimates. Extensive experiments on both simulated datasets and real-world satellite videos demonstrate that the proposed framework consistently achieves state-of-the-art performance in cloud detection and removal while exhibiting superior temporal consistency, uncertainty quantification capability, and generalization across diverse cloud conditions. The source code will be available at https://github.com/XyJin99/C3Net.

### Overall
 ![image](/figures/network.png)

## Dataset Preparation
We improved our previous work [VCDFormer](https://github.com/XyJin99/VCDFormer) to provide a valid benchmark for our joint cloud detection and removal framework.
Please download our dataset in 
 * Baidu Netdisk [WHU-SVideo](https://pan.baidu.com/s/1z9vHvQX6ZcggRydDUV-WJQ) Code: CHds
 * Zenodo: Uploading...

### Quantitative results
Cloud Detection Comparison
 ![image](/figures/quanti_vcd.png)

 Cloud Removal Comparison
 ![image](/figures/quanti_vcr.png)
 
### Qualitative results
Cloud Detection Comparison
 ![image](/figures/vcd.png)

 Cloud Removal Comparison
 ![image](/figures/vcr.png)
#### More details can be found in our paper!

## Contact
If you have any questions or suggestions, feel free to contact me. 😊  
Email: jin_xy@whu.edu.cn

## Our Related Works
If you are interested in our work, here are three related works [VCDFormer](https://www.sciencedirect.com/science/article/pii/S1569843225001128) for satellite video cloud detection, [RFE-VCR](https://www.sciencedirect.com/science/article/abs/pii/S092427162400248X) for satellite video cloud removal, and [CloudHandler](https://ieeexplore.ieee.org/document/11724586) for satellite video joint cloud detection and removal. Our C3Net is built upon the foundations of these previous studies. We would greatly appreciate your citation. 😊😊

```
@article{jin2026cloudhandler,
  title={CloudHandler: Unifying Satellite Video Cloud Detection and Removal in a Joint Framework},
  author={Jin, Xianyu and Yuan, Qiangqiang and He, Jiang and Xiao, Yi and Zhang, Liangpei},
  journal={IEEE Transactions on Image Processing},
  year={2026},
  publisher={IEEE}
}

@article{jin2025vcdformer,
  title={VCDFormer: Investigating cloud detection approaches in sub-second-level satellite videos},
  author={Jin, Xianyu and He, Jiang and Xiao, Yi and Lihe, Ziyang and Li, Jie and Yuan, Qiangqiang},
  journal={International Journal of Applied Earth Observation and Geoinformation},
  volume={138},
  pages={104465},
  year={2025},
  publisher={Elsevier}
}

@article{jin2024rfe,
  title={RFE-VCR: Reference-enhanced transformer for remote sensing video cloud removal},
  author={Jin, Xianyu and He, Jiang and Xiao, Yi and Lihe, Ziyang and Liao, Xusi and Li, Jie and Yuan, Qiangqiang},
  journal={ISPRS Journal of Photogrammetry and Remote Sensing},
  volume={214},
  pages={179--192},
  year={2024},
  publisher={Elsevier}
}
```
