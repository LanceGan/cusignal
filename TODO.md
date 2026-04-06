1.目前./include/cusignal/gpu/中的头文件只是简单的中转引用./include/cusignal/目录下的GPU算子头文件，这并不是我希望的。我希望的是将./include/cusignal/目录下的GPU算子头文件搬移到./include/cusignal/gpu/中，使./include/cusignal/这个目录下只存在core、cpu、gpu三个部分.
2.另外，请删除掉./include/cusignal/radartools_cpu.h，我们已经在./include/cusignal/cpu/radartools_cpu.h中实现了。
3.在./src/cpu/目录下存在common这个文件夹，里面有common.h这个头文件。是否能够删除common这个文件夹，我希望./src/cpu/ 能和 ./src/gpu/ 完全对齐。

